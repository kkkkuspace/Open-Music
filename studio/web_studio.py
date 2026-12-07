# -*- coding: utf-8 -*-
"""Open-Music — Local Visual Singing Cover, Speech VC & TTS Web Console.

Reuses Applio's built-in Python + Gradio environment (supports Gradio 4, 5, and 6).
All GPU workloads (BS-RoFormer, Karaoke, Demucs, RVC, CosyVoice3) run inside clean
one-shot subprocesses guarded by a GPU lock, keeping idle GPU VRAM at 0 MB.

Output hygiene:
  - Strictly ONE finished `<song>.mp3` per song in `outputs/songs/`
  - All intermediate stems & session metadata are isolated in `_cache_stems/`
    with a one-click Delete Process Files button right in the Web UI.
"""
import argparse
import datetime
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser
from typing import Dict, List, Optional, Tuple

import gradio as gr
import soundfile as sf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from studio.config_loader import load_config

GRADIO_MAJOR = int(getattr(gr, "__version__", "4.0.0").split(".")[0])

STUDIO_DIR = os.path.dirname(os.path.abspath(__file__))
SING_SCRIPT = os.path.join(STUDIO_DIR, "sing_song.py")
SPEECH_SCRIPT = os.path.join(STUDIO_DIR, "convert_speech.py")
TTS_SCRIPT = os.path.join(STUDIO_DIR, "tts_worker.py")

GPU_LOCK = threading.Lock()

MEDIA_EXTS = [
    ".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".opus", ".wma",
    ".mp4", ".mkv", ".mov", ".webm",
]
AUDIO_EXTS = (".mp3", ".wav", ".flac", ".m4a", ".ogg")

SEP_MODES = {
    "三轨分层 · BS-RoFormer + Karaoke（拆主唱+和声+背景音，防混杂推荐）": "roformer3",
    "高清两轨 · BS-RoFormer（全人声+背景音，比 Demucs 更净）": "roformer2",
    "快速两轨 · htdemucs（最快，适合纯独唱）": "demucs",
}

BACKING_MODES = {
    "方案 A：保留原和声并柔和压低（推荐 · 副歌饱满不打架）": "keep",
    "方案 B：完全去除和声（纯净独唱 · 仅主唱+背景音）": "remove",
    "方案 C：和声也单独 RVC 变声后推远混入（全轨同声线）": "convert",
}

TTS_PRESETS = {
    "calm": "今天傍晚的风很舒服，窗外天色一点一点暗下来，橘黄色的云霞慢慢散开在屋顶后面。泡一杯温热的茶放在桌角，整个房间安安静静的。",
    "bright": "你看那边天空，云层裂开了一道金色的缝隙，光束笔直地洒在远处的山坡上，漂亮极了！没想到雨一停，整个世界一下子就明亮起来。",
    "lyrical": "风轻轻掠过山谷，带走了盛夏最后的燥热，留下一片澄澈而辽阔的秋光。远方的山峦在薄雾中若隐若现，像一幅晕染开来的水墨长卷。",
}


class _NullLock:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _audio_kwargs(**kwargs) -> dict:
    if GRADIO_MAJOR >= 6:
        kwargs["buttons"] = ["download"]
    else:
        kwargs["show_download_button"] = True
    return kwargs


def safe_stem(name: str, fallback: str = "audio") -> str:
    s = re.sub(r'[\\/:*?"<>|]+', "_", (name or "").strip())
    return s[:64] if s else fallback


def discover_models(models_dir: str) -> Dict[str, dict]:
    entries: List[Tuple[int, str, dict]] = []
    if not models_dir or not os.path.isdir(models_dir):
        return {}

    for root, _, files in os.walk(models_dir):
        pths = sorted([f for f in files if f.lower().endswith(".pth")])
        if not pths:
            continue
        idxs = sorted([f for f in files if f.lower().endswith(".index")])
        idx_path = os.path.join(root, idxs[0]) if idxs else ""
        rel_dir = os.path.relpath(root, models_dir)
        group = "" if rel_dir == "." else rel_dir.replace("\\", "/")

        for p in pths:
            full = os.path.join(root, p)
            stem = os.path.splitext(p)[0]
            low = stem.lower()
            prio = 10 if "recommended" in low else 50
            short_tag = re.sub(r"_recommended$", "", stem, flags=re.IGNORECASE)
            prefix = f"[{group}] " if group else ""
            badge = " ★ 推荐" if "recommended" in low else ""
            idx_hint = "" if idx_path else " (无 .index)"
            label = f"{prefix}{short_tag}{badge}{idx_hint}"
            entries.append((prio, label, {
                "pth": full,
                "index": idx_path,
                "tag": short_tag,
                "filename": p,
            }))

    entries.sort(key=lambda x: (x[0], x[1]))
    return {label: info for _, label, info in entries}


def run_worker_streaming(cmd: List[str], use_gpu: bool = True):
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    lines: List[str] = []
    parsed_json: Optional[dict] = None

    lock_ctx = GPU_LOCK if use_gpu else _NullLock()
    with lock_ctx:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            bufsize=1,
        )
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.rstrip("\r\n")
            if line.startswith("RESULT_JSON:"):
                try:
                    parsed_json = json.loads(line[len("RESULT_JSON:"):])
                except json.JSONDecodeError:
                    pass
                continue
            if line.strip():
                lines.append(line)
                yield False, "\n".join(lines[-40:]), None, 0
        rc = proc.wait()
        yield True, "\n".join(lines[-60:]), parsed_json, rc


def open_folder_native(folder: str):
    path = os.path.normpath(folder)
    os.makedirs(path, exist_ok=True)
    try:
        if sys.platform == "win32":
            subprocess.Popen(["explorer", path])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
        gr.Info(f"已打开文件夹：{path}")
    except Exception as e:
        gr.Warning(f"无法自动打开文件夹：{e}")


def get_audio_meta(path: str) -> str:
    if not path or not os.path.isfile(path):
        return "未选择音频文件。"
    size_mb = os.path.getsize(path) / (1024 * 1024)
    mtime = datetime.datetime.fromtimestamp(os.path.getmtime(path)).strftime("%Y-%m-%d %H:%M:%S")
    dur_str = ""
    try:
        info = sf.info(path)
        mins, secs = divmod(int(round(info.duration)), 60)
        dur_str = f" · 时长 **{mins:02d}:{secs:02d}** · {info.samplerate} Hz / {info.channels}ch"
    except Exception:
        pass
    return (
        f"**当前文件**：`{os.path.basename(path)}`\n\n"
        f"- 大小：**{size_mb:.2f} MB**{dur_str}\n"
        f"- 更新时间：{mtime}"
    )


CUSTOM_CSS = """
.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto !important;
}
.om-banner {
    background: linear-gradient(125deg, #1e293b 0%, #334155 48%, #0f172a 100%);
    border-radius: 14px;
    padding: 18px 24px;
    color: #f8fafc;
    margin-bottom: 12px;
    border: 1px solid rgba(244, 114, 182, 0.28);
}
.om-banner h1 {
    margin: 0 0 6px 0;
    font-size: 1.52rem;
    font-weight: 700;
    color: #fff1f2;
}
.om-banner p {
    margin: 0;
    font-size: 0.92rem;
    color: #cbd5e1;
    line-height: 1.5;
}
.om-pill {
    display: inline-block;
    background: rgba(244, 114, 182, 0.20);
    border: 1px solid rgba(244, 114, 182, 0.45);
    color: #fce7f3;
    border-radius: 999px;
    padding: 2px 10px;
    font-size: 0.78rem;
    margin-right: 6px;
    margin-top: 8px;
}
.status-card {
    background: rgba(15, 23, 42, 0.04);
    border: 1px solid rgba(148, 163, 184, 0.3);
    border-radius: 10px;
    padding: 12px 16px;
}
"""


def build_app(cfg: dict) -> gr.Blocks:
    cfg_file = cfg["config_file"]
    applio_py = cfg["engines"]["applio_python"] or sys.executable
    cosy_py = cfg["engines"]["cosyvoice_python"]
    models_dir = cfg["paths"]["models_dir"]
    out_songs = cfg["paths"]["out_songs_dir"]
    out_speech = cfg["paths"]["out_speech_dir"]
    out_tts = cfg["paths"]["out_tts_dir"]
    cache_stems = cfg["paths"]["cache_stems_dir"]
    last_session_json = os.path.join(cache_stems, "_last_session.json")

    for d in (models_dir, out_songs, out_speech, out_tts, cache_stems):
        os.makedirs(d, exist_ok=True)

    library_categories = {
        "🎤 翻唱成品目录 (outputs/songs)": out_songs,
        "🗣️ 语音变声输出 (outputs/speech)": out_speech,
        "✍️ 文字合成输出 (outputs/tts)": out_tts,
        "🎵 专辑 · 混音版 (outputs/album/mix)": cfg["paths"]["album_mix_dir"],
        "🎙️ 专辑 · 纯人声清唱 (outputs/album/acappella)": cfg["paths"]["album_acappella_dir"],
    }

    def load_last_session() -> dict:
        if os.path.isfile(last_session_json):
            try:
                with open(last_session_json, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("vc_wav") and os.path.isfile(data["vc_wav"]):
                    return data
            except Exception:
                pass
        return {}

    def save_last_session(data: dict):
        try:
            with open(last_session_json, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def get_cache_stats() -> Tuple[int, float]:
        count, total_bytes = 0, 0
        if os.path.isdir(cache_stems):
            for dp, _, fns in os.walk(cache_stems):
                for fn in fns:
                    try:
                        total_bytes += os.path.getsize(os.path.join(dp, fn))
                        count += 1
                    except OSError:
                        pass
        return count, total_bytes / (1024 * 1024)

    def handle_clear_stem_cache():
        count, mb = get_cache_stats()
        if os.path.isdir(cache_stems):
            for entry in os.listdir(cache_stems):
                p = os.path.join(cache_stems, entry)
                try:
                    if os.path.isdir(p):
                        shutil.rmtree(p, ignore_errors=True)
                    else:
                        os.remove(p)
                except OSError:
                    pass
        if count == 0:
            gr.Info("过程缓存目录已经是空的，无需清理。")
            return "🧹 **过程缓存目录 `_cache_stems/` 已经是空的**（`outputs/songs/` 中的成品 MP3 完好保留）。", {}
        gr.Info(f"已清理 {count} 个过程文件，释放 {mb:.1f} MB 空间！")
        return (
            f"🗑️ **已清理全部歌曲过程文件**：删除 `{count}` 个缓存文件，释放 **`{mb:.1f} MB`** 磁盘空间。\n\n"
            f"- `outputs/songs/` 中的所有最终成品 `.mp3` 均未受任何影响。",
            {},
        )

    def list_category_files(cat_label: str) -> List[str]:
        folder = library_categories.get(cat_label, "")
        if not folder or not os.path.isdir(folder):
            return []
        files = [
            f for f in os.listdir(folder)
            if f.lower().endswith(AUDIO_EXTS) and not f.startswith("_") and not f.startswith(".")
        ]
        if folder in (out_songs, out_speech, out_tts):
            files.sort(key=lambda fn: os.path.getmtime(os.path.join(folder, fn)), reverse=True)
        else:
            files.sort(key=lambda fn: fn.lower())
        return files

    def refresh_models():
        m = discover_models(models_dir)
        choices = list(m.keys())
        val = choices[0] if choices else None
        gr.Info(f"扫描完成，发现 {len(choices)} 个 RVC 模型。")
        return (
            gr.update(choices=choices, value=val),
            gr.update(choices=choices, value=val),
            gr.update(choices=choices, value=val),
        )

    def handle_sing_cover(
        song_file, vocals_file, inst_file,
        model_label, sep_mode_label, dereverb, backing_mode_label, backing_db,
        pitch, inst_db, f0_method, volume_envelope, protect, index_rate, enable_deess,
        remix_state,
    ):
        models = discover_models(models_dir)
        if not model_label or model_label not in models:
            raise gr.Error(f"未找到 RVC 模型，请将 .pth 和 .index 放入 {models_dir} 后点击刷新。")
        if not song_file and not vocals_file:
            raise gr.Error("请先拖入原曲音频/视频，或在折叠面板中传入分离好的干声。")

        minfo = models[model_label]
        sep_mode = SEP_MODES.get(sep_mode_label, "roformer3")
        backing_mode = BACKING_MODES.get(backing_mode_label, "keep")
        src_path = vocals_file if vocals_file else song_file
        stem_name = safe_stem(os.path.splitext(os.path.basename(src_path))[0], "song")

        cmd = [
            applio_py, SING_SCRIPT,
            "--config", cfg_file,
            "--outdir", out_songs,
            "--cache-dir", cache_stems,
            "--model-pth", minfo["pth"],
            "--model-index", minfo["index"],
            "--stem-name", stem_name,
            "--sep-mode", sep_mode,
            "--backing-mode", backing_mode,
            "--backing-db", f"{float(backing_db):.1f}",
            "--pitch", str(int(pitch)),
            "--f0-method", f0_method,
            "--index-rate", f"{float(index_rate):.2f}",
            "--protect", f"{float(protect):.2f}",
            "--volume-envelope", f"{float(volume_envelope):.2f}",
            "--inst-db", f"{float(inst_db):.2f}",
            "--keep-stems",
        ]
        if dereverb:
            cmd.append("--dereverb")
        if not enable_deess:
            cmd.append("--no-deess")
        if vocals_file:
            cmd += ["--vocals", vocals_file]
            if inst_file:
                cmd += ["--inst", inst_file]
        else:
            cmd.append(song_file)

        yield (
            gr.skip(),
            f"⏳ **正在启动任务**：`{os.path.basename(src_path)}`\n\n模型：`{minfo['filename']}` · 分离：`{sep_mode}` · 和声策略：`{backing_mode}` · 变调 `{int(pitch):+d}`",
            "正在排队获取显卡资源...",
            remix_state,
        )

        last_log = ""
        result_data = None
        rc = -1
        stage_msg = f"⏳ **[1/4] 正在进行人声分层分离（`{sep_mode}`）**：`{stem_name}`..."
        for done, log_txt, payload, code in run_worker_streaming(cmd, use_gpu=True):
            last_log = log_txt
            if not done:
                if "[4/4]" in log_txt:
                    stage_msg = f"⏳ **[4/4] 正在导出唯一成品 `{stem_name}.mp3`**..."
                elif "[3/4]" in log_txt:
                    stage_msg = f"⏳ **[3/4] 正在执行 RVC 推理（约 20~45 秒，请勿刷新页面）**：`{stem_name}`（`{minfo['tag']}`）..."
                elif "[2/4]" in log_txt:
                    stage_msg = f"⏳ **[2/4] 正在预处理主唱干声（75Hz 高通 + 温柔门限）**：`{stem_name}`..."
                elif "Stage 2.5" in log_txt:
                    stage_msg = f"⏳ **[1/4 · 阶段 2.5] 正在去除主唱原混响 (De-Reverb)**：`{stem_name}`..."
                elif "Stage 2" in log_txt:
                    stage_msg = f"⏳ **[1/4 · 阶段 2] 正在拆分主唱与和声伴唱 (Mel-Band RoFormer Karaoke)**：`{stem_name}`..."
                elif "Stage 1" in log_txt:
                    stage_msg = f"⏳ **[1/4 · 阶段 1] 正在分离全人声与背景音 (BS-RoFormer)**：`{stem_name}`..."
                yield (gr.skip(), stage_msg, log_txt, remix_state)
            else:
                result_data = payload
                rc = code

        if rc != 0 or not result_data:
            err_log_path = os.path.join(cache_stems, "_last_error.log")
            try:
                with open(err_log_path, "w", encoding="utf-8") as ef:
                    ef.write(last_log)
            except Exception:
                pass
            oom_hint = (
                "\n\n> **显存提示**：检测到 CUDA 显存不足，建议先关闭后台占用显存的程序后重试。"
                if "out of memory" in last_log.lower() else ""
            )
            gr.Warning(f"一键翻唱处理失败（退出码 {rc}），请查看右侧运行日志。")
            yield (
                gr.skip(),
                f"❌ **一键翻唱未能完成（退出码 `{rc}`）**{oom_hint}\n\n- 详细报错见下方运行日志。",
                last_log,
                remix_state,
            )
            return

        final_mp3 = result_data.get("final_mp3") or result_data.get("mix_mp3") or None
        new_state = {
            "vc_wav": result_data.get("vc_wav", ""),
            "inst_wav": result_data.get("inst_wav", ""),
            "backing_wav": result_data.get("backing_wav", ""),
            "backing_vc_wav": result_data.get("backing_vc_wav", ""),
            "song_name": result_data.get("song_name", stem_name),
            "model_name": result_data.get("model_name", minfo["filename"]),
        }
        save_last_session(new_state)

        bk_desc = (
            f"三轨已分离（`{result_data.get('backing_mode')}` @ `{float(backing_db):+.1f} dB`）"
            if new_state["backing_wav"] else "两轨模式"
        )
        summary = (
            f"✅ **一键翻唱完成！耗时 `{result_data.get('elapsed_s', 0):.1f}s`**\n\n"
            f"- 唯一成品：`outputs/songs/{new_state['song_name']}.mp3`\n"
            f"- 模型：`{new_state['model_name']}` · 分离：`{sep_mode}`{' + De-Reverb' if dereverb else ''} · 和声：{bk_desc}\n"
            f"- 变调：`{int(pitch):+d}` 半音 · 伴奏微调：`{float(inst_db):+.1f} dB`\n"
            f"- 提示：修改左侧和声策略或伴奏音量后点 **⚡ 快速仅重混** 可原地更新成品；不需要重混时可点 **🗑️ 一键删除所有过程文件**。"
        )
        yield (final_mp3, summary, last_log, new_state)

    def handle_fast_remix(backing_mode_label, backing_db, inst_db, enable_deess, remix_state):
        state = remix_state if (isinstance(remix_state, dict) and remix_state.get("vc_wav")) else load_last_session()
        vc_wav = state.get("vc_wav", "")
        inst_wav = state.get("inst_wav", "")
        backing_wav = state.get("backing_wav", "")
        backing_vc_wav = state.get("backing_vc_wav", "")
        song_name = state.get("song_name") or state.get("prefix") or "remix"
        if not vc_wav or not os.path.isfile(vc_wav):
            raise gr.Error("还没有可重混的干声缓存，请先完成一次「🚀 开始一键翻唱」。")

        backing_mode = BACKING_MODES.get(backing_mode_label, "keep")
        note = ""
        chosen_bk = ""
        if backing_mode == "convert":
            if backing_vc_wav and os.path.isfile(backing_vc_wav):
                chosen_bk = backing_vc_wav
            elif backing_wav and os.path.isfile(backing_wav):
                chosen_bk = backing_wav
                backing_mode = "keep"
                note = "\n- ⚠️ 上次未选择方案 C 生成变声和声，已自动回退为方案 A（原和声）。"
        elif backing_mode == "keep" and backing_wav and os.path.isfile(backing_wav):
            chosen_bk = backing_wav

        cmd = [
            applio_py, SING_SCRIPT,
            "--config", cfg_file,
            "--remix-only",
            "--vc-wav", vc_wav,
            "--outdir", out_songs,
            "--cache-dir", cache_stems,
            "--stem-name", song_name,
            "--inst-db", f"{float(inst_db):.2f}",
            "--backing-mode", backing_mode,
            "--backing-db", f"{float(backing_db):.1f}",
        ]
        if inst_wav and os.path.isfile(inst_wav):
            cmd += ["--inst", inst_wav]
        if chosen_bk:
            cmd += ["--backing-wav", chosen_bk]
        if not enable_deess:
            cmd.append("--no-deess")

        yield (
            gr.skip(),
            f"⚡ **正在快速仅重混 `{song_name}.mp3`**（纯 CPU，和声模式：`{backing_mode}`）...",
            "正在应用新和声比例与伴奏平衡...",
            state,
        )

        last_log = ""
        result_data = None
        rc = -1
        for done, log_txt, payload, code in run_worker_streaming(cmd, use_gpu=False):
            last_log = log_txt
            if done:
                result_data = payload
                rc = code

        if rc != 0 or not result_data:
            gr.Warning(f"快速重混失败（退出码 {rc}），请查看右侧运行日志。")
            yield (gr.skip(), f"❌ **快速重混失败（退出码 `{rc}`）**，请查看下方日志。", last_log, state)
            return

        bk_summary = (
            f"`{result_data.get('backing_mode')}`"
            + (f" @ `{float(backing_db):+.1f} dB`" if result_data.get("backing_used") else "（已完全静音去除）")
        )
        summary = (
            f"⚡ **快速重混完成！耗时 `{result_data.get('elapsed_s', 0):.1f}s`**（已原地更新 `outputs/songs/{song_name}.mp3`）\n\n"
            f"- 和声：{bk_summary} · 伴奏微调：`{float(inst_db):+.1f} dB`{note}"
        )
        yield (result_data.get("final_mp3") or result_data.get("mix_mp3") or None, summary, last_log, state)

    def handle_speech_vc(speech_audio, model_label, pitch, f0_method, volume_envelope, protect, index_rate):
        if not speech_audio or not os.path.isfile(speech_audio):
            raise gr.Error("请先上传语音文件或点击麦克风现场录音。")
        models = discover_models(models_dir)
        if not model_label or model_label not in models:
            raise gr.Error(f"未找到所选模型，请检查 {models_dir}。")
        minfo = models[model_label]

        orig_base = os.path.splitext(os.path.basename(speech_audio))[0]
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        stem = f"mic_{ts}" if orig_base.lower() in ("audio", "recording", "tmp") else f"{safe_stem(orig_base, 'speech')}_{ts}"

        cmd = [
            applio_py, SPEECH_SCRIPT,
            speech_audio,
            "--config", cfg_file,
            "--outdir", out_speech,
            "--model-pth", minfo["pth"],
            "--model-index", minfo["index"],
            "--model-tag", minfo["tag"],
            "--stem-name", stem,
            "--pitch", str(int(pitch)),
            "--f0-method", f0_method,
            "--index-rate", f"{float(index_rate):.2f}",
            "--protect", f"{float(protect):.2f}",
            "--volume-envelope", f"{float(volume_envelope):.2f}",
        ]

        yield (
            gr.skip(), gr.skip(),
            f"⏳ **正在执行语音变声**（模型：`{minfo['filename']}`，变调 `{int(pitch):+d}`）...",
            "正在加载 RVC 模型并转换语音...",
        )

        last_log = ""
        result_data = None
        rc = -1
        for done, log_txt, payload, code in run_worker_streaming(cmd, use_gpu=True):
            last_log = log_txt
            if not done:
                yield (gr.skip(), gr.skip(), "⏳ **正在转换语音并导出 WAV + MP3**...", log_txt)
            else:
                result_data = payload
                rc = code

        if rc != 0 or not result_data:
            oom_hint = "\n\n> **显存提示**：检测到 CUDA 显存不足，请关闭后台占用显存的程序后重试。" if "out of memory" in last_log.lower() else ""
            gr.Warning(f"语音变声失败（退出码 {rc}），请查看右侧日志。")
            yield (gr.skip(), gr.skip(), f"❌ **语音变声失败（退出码 `{rc}`）**{oom_hint}", last_log)
            return

        out_mp3 = result_data.get("out_mp3")
        out_wav = result_data.get("out_wav")
        dur_txt = ""
        try:
            info = sf.info(out_wav)
            dur_txt = f" · 时长 `{info.duration:.2f}s` ({info.samplerate} Hz)"
        except Exception:
            pass
        summary = (
            f"✅ **语音变声完成！耗时 `{result_data.get('elapsed_s', 0):.1f}s`**{dur_txt}\n\n"
            f"- 模型：`{result_data.get('model_name')}` · 变调：`{int(pitch):+d}` 半音 · 算法：`{f0_method}`"
        )
        yield (out_mp3, out_wav, summary, last_log)

    def handle_tts_synth(text, speed, seed, pause_ms, apply_rvc, rvc_model_label, ref_audio_path, ref_text):
        text = (text or "").strip()
        if not text:
            raise gr.Error("请输入要合成的文本。")
        if not cosy_py or not os.path.isfile(cosy_py):
            raise gr.Error("未配置或未找到本地 CosyVoice3 Python 环境，请在 config.yaml 中填写 engines.cosyvoice_python。")

        ref_audio = (ref_audio_path or "").strip() or cfg["reference"]["audio"]
        if not os.path.isfile(ref_audio):
            raise gr.Error(f"参考音频不存在：{ref_audio}。请在 config.yaml 或下方参考音频设置中指定有效 WAV 文件。")
        ref_txt = (ref_text or "").strip() or cfg["reference"]["text"]
        if not ref_txt:
            raise gr.Error("请填写参考音频对应的逐字台词文本。")

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        snippet = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", "", text)[:12] or "tts"
        out_wav = os.path.join(out_tts, f"tts_{ts}_{snippet}.wav")

        tmp_dir = tempfile.mkdtemp(prefix="om_tts_")
        text_file = os.path.join(tmp_dir, "text.txt")
        ref_text_file = os.path.join(tmp_dir, "ref_text.txt")
        with open(text_file, "w", encoding="utf-8") as f:
            f.write(text)
        with open(ref_text_file, "w", encoding="utf-8") as f:
            f.write(ref_txt)

        cmd = [
            cosy_py, TTS_SCRIPT,
            "--config", cfg_file,
            "--text-file", text_file,
            "--out", out_wav,
            "--ref-audio", ref_audio,
            "--ref-text-file", ref_text_file,
            "--seed", str(int(seed)),
            "--speed", f"{float(speed):.2f}",
            "--pause-ms", str(int(pause_ms)),
        ]

        yield (
            gr.skip(), gr.skip(),
            f"⏳ **正在调用本地 Fun-CosyVoice3-0.5B 合成语音**（共 `{len(text)}` 字，语速 `{float(speed):.2f}x`）...",
            "正在启动 CosyVoice3 独立子进程并加载模型...",
        )

        last_log = ""
        tts_res = None
        rc = -1
        try:
            for done, log_txt, payload, code in run_worker_streaming(cmd, use_gpu=True):
                last_log = log_txt
                if not done:
                    yield (gr.skip(), gr.skip(), "⏳ **CosyVoice3 正在合成语音**...", log_txt)
                else:
                    tts_res = payload
                    rc = code
        finally:
            for p in (text_file, ref_text_file):
                try:
                    os.remove(p)
                except OSError:
                    pass
            try:
                os.rmdir(tmp_dir)
            except OSError:
                pass

        if rc != 0 or not tts_res:
            oom_hint = "\n\n> **显存提示**：检测到 CUDA 显存不足，请关闭后台占用显存的程序后重试。" if "out of memory" in last_log.lower() else ""
            gr.Warning(f"CosyVoice3 合成失败（退出码 {rc}），请查看下方日志。")
            yield (gr.skip(), gr.skip(), f"❌ **CosyVoice3 合成失败（退出码 `{rc}`）**{oom_hint}", last_log)
            return

        rvc_out_audio = None
        rvc_note = ""
        if apply_rvc:
            models = discover_models(models_dir)
            if rvc_model_label in models:
                minfo = models[rvc_model_label]
                yield (
                    tts_res["out_wav"], gr.skip(),
                    f"⏳ **CosyVoice3 合成完成**（相似度 `{tts_res['spk_sim']:.4f}`），正在执行 RVC `{minfo['tag']}` 二次润色...",
                    last_log + f"\n\n[RVC] Launching {minfo['filename']} polish...",
                )
                rvc_cmd = [
                    applio_py, SPEECH_SCRIPT,
                    tts_res["out_wav"],
                    "--config", cfg_file,
                    "--outdir", out_tts,
                    "--model-pth", minfo["pth"],
                    "--model-index", minfo["index"],
                    "--model-tag", f"{minfo['tag']}_polish",
                    "--stem-name", os.path.splitext(os.path.basename(out_wav))[0],
                    "--pitch", "0",
                    "--f0-method", cfg["defaults"]["f0_method"],
                    "--index-rate", "0.40",
                    "--protect", "0.33",
                    "--volume-envelope", "0.30",
                ]
                rvc_res = None
                rvc_rc = -1
                for done, rlog, rpayload, rcode in run_worker_streaming(rvc_cmd, use_gpu=True):
                    if done:
                        last_log = last_log + "\n\n--- RVC 二次润色 ---\n" + rlog
                        rvc_res = rpayload
                        rvc_rc = rcode
                if rvc_rc == 0 and rvc_res:
                    rvc_out_audio = rvc_res.get("out_mp3") or rvc_res.get("out_wav")
                    rvc_note = f"\n- ✨ RVC 二次润色：`{minfo['filename']}` 已生成（耗时 `{rvc_res.get('elapsed_s', 0):.1f}s`）"
                else:
                    rvc_note = "\n- ⚠️ RVC 二次润色未成功，CosyVoice3 原版音频已正常保存。"

        sim = float(tts_res.get("spk_sim", 0.0))
        sim_badge = "极高还原" if sim >= 0.85 else ("良好" if sim >= 0.75 else "建议换 Seed 重试")
        tail_db = float(tts_res.get("tail_80ms_db", -40.0))
        tail_badge = "收尾干净" if tail_db < -20.0 else "尾音偏响，建议句末加句号重试"

        summary = (
            f"✅ **CosyVoice3 合成完成！总耗时 `{tts_res.get('total_time_s', 0):.1f}s`**（推理 `{tts_res.get('gen_time_s', 0):.1f}s`）\n\n"
            f"- **CAM++ 声纹相似度**：`{sim:.4f}`（{sim_badge}）\n"
            f"- **时长 / 语速**：`{tts_res.get('duration_s', 0):.2f}s` · `{tts_res.get('chars_per_sec', 0):.2f} 字/秒` · 分段数 `{tts_res.get('chunks', 1)}`\n"
            f"- **音质体检**：峰值 `{tts_res.get('peak_db', 0):.1f} dBFS` · 削波 `{tts_res.get('clipped', 0)}` · 尾音 `{tail_db:.1f} dB`（{tail_badge}）\n"
            f"- **本次 Seed**：`{tts_res.get('seed')}` · 语速倍率 `{tts_res.get('speed', 1.0):.2f}x`{rvc_note}"
        )
        yield (tts_res["out_wav"], rvc_out_audio, summary, last_log)

    def handle_library_category(cat_label: str):
        files = list_category_files(cat_label)
        if not files:
            return gr.update(choices=[], value=None), None, f"当前分类 `{cat_label}` 暂无音频文件。"
        first_path = os.path.join(library_categories[cat_label], files[0])
        return (
            gr.update(choices=files, value=files[0]),
            first_path,
            f"共找到 **{len(files)}** 个音频文件。\n\n" + get_audio_meta(first_path),
        )

    def handle_library_select(cat_label: str, filename: str):
        folder = library_categories.get(cat_label, "")
        if not filename or not folder:
            return None, "请选择一个音频文件。"
        full = os.path.join(folder, filename)
        if not os.path.isfile(full):
            return None, f"文件不存在：`{os.path.basename(full)}`"
        files = list_category_files(cat_label)
        idx_str = f"（第 {files.index(filename) + 1} / {len(files)} 首）" if filename in files else ""
        return full, f"{idx_str}\n\n" + get_audio_meta(full)

    def handle_library_step(cat_label: str, current_file: str, delta: int):
        files = list_category_files(cat_label)
        if not files:
            return gr.update(choices=[], value=None), None, "当前目录暂无音频文件。"
        new_idx = (files.index(current_file) + delta) % len(files) if current_file in files else 0
        pick = files[new_idx]
        full = os.path.join(library_categories[cat_label], pick)
        return (
            gr.update(choices=files, value=pick),
            full,
            f"（第 **{new_idx + 1} / {len(files)}** 首）\n\n" + get_audio_meta(full),
        )

    models = discover_models(models_dir)
    model_choices = list(models.keys())
    default_model = model_choices[0] if model_choices else None
    default_cat = list(library_categories.keys())[0]
    init_files = list_category_files(default_cat)
    init_file_val = init_files[0] if init_files else None
    init_audio_path = os.path.join(library_categories[default_cat], init_file_val) if init_file_val else None
    init_meta = (
        f"共找到 **{len(init_files)}** 个音频文件。\n\n" + get_audio_meta(init_audio_path)
        if init_audio_path else "当前目录暂无音频文件，完成一次翻唱后点刷新即可试听。"
    )
    init_session = load_last_session()
    init_cache_cnt, init_cache_mb = get_cache_stats()

    blocks_kwargs = {"title": "Open-Music Studio · 本地离线翻唱与语音工作台"}
    if GRADIO_MAJOR < 6:
        blocks_kwargs["theme"] = gr.themes.Soft(primary_hue="rose", secondary_hue="amber", neutral_hue="slate")
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        remix_state = gr.State(value=init_session)

        gr.HTML(
            """
            <div class="om-banner">
              <h1>🎙️ Open-Music Studio · 本地离线翻唱 &amp; 语音工作台</h1>
              <p>一站式本地调度 <b>BS-RoFormer + Karaoke 三轨分层</b> / <b>Applio RVC</b> / <b>Fun-CosyVoice3-0.5B</b>，完全离线运行；请仅使用本人或已获明确授权的声音素材，公开发布时请依规标注 AI 生成内容。</p>
              <div>
                <span class="om-pill">三轨分层: 主唱 + 和声伴唱 + 纯背景音</span>
                <span class="om-pill">防换气电音: RMVPE · ve=0.25 · protect=0.33</span>
                <span class="om-pill">每首严格单成品输出 + 一键清理过程文件</span>
                <span class="om-pill">8GB 显存安全滑窗 · 0 MB 常驻显存</span>
              </div>
            </div>
            """
        )

        with gr.Tabs():
            # TAB 1: ONE-CLICK SINGING COVER
            with gr.Tab("🎤 一键翻唱"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        song_file = gr.File(
                            label="拖入原曲音频或视频（支持 .mp3 / .wav / .flac / .m4a / .mp4）",
                            file_types=MEDIA_EXTS,
                            type="filepath",
                        )
                        with gr.Accordion("已有分离好的干声 + 伴奏？（可选，跳过自动分离）", open=False):
                            vocals_file = gr.File(label="纯主唱干声 (vocals.wav)", file_types=list(AUDIO_EXTS), type="filepath")
                            inst_file = gr.File(label="纯伴奏 (no_vocals.wav)", file_types=list(AUDIO_EXTS), type="filepath")

                        with gr.Row():
                            sing_model = gr.Dropdown(
                                choices=model_choices,
                                value=default_model,
                                label="选择 RVC 音色模型（扫描 models/ 目录）",
                                scale=4,
                            )
                            btn_refresh_models = gr.Button("🔄 刷新模型", size="sm", scale=1)

                        sing_sep_mode = gr.Dropdown(
                            choices=list(SEP_MODES.keys()),
                            value=list(SEP_MODES.keys())[0],
                            label="🎛️ 人声分层引擎（解决副歌和声混杂）",
                            info="三轨分层会把歌曲拆成「主唱 + 和声伴唱 + 纯背景音」，仅把纯净主唱送入 RVC。",
                        )
                        sing_backing_mode = gr.Radio(
                            choices=list(BACKING_MODES.keys()),
                            value=list(BACKING_MODES.keys())[0],
                            label="和声（人声伴奏）处理策略（支持在「⚡ 快速仅重混」中秒切）",
                        )
                        with gr.Row():
                            sing_backing_db = gr.Slider(
                                minimum=-12.0, maximum=2.0, value=cfg["defaults"]["singing"]["backing_db"], step=0.5,
                                label="和声音量微调 (dB)",
                                info="方案 A/C 生效；-4 dB 柔和退后不抢主唱",
                            )
                            sing_dereverb = gr.Checkbox(
                                value=False,
                                label="✨ 主唱入模前去原唱混响 (De-Reverb)",
                                info="适合原曲混响重 / 现场版歌曲",
                            )

                        sing_pitch = gr.Slider(
                            minimum=-12, maximum=12, value=0, step=1,
                            label="升降调（半音）",
                            info="同音区填 0；跨性别翻唱常需 ±5 ~ ±12 半音。",
                        )
                        with gr.Row():
                            p_btn_m3 = gr.Button("降调 -3", size="sm")
                            p_btn_0 = gr.Button("原调 0", size="sm")
                            p_btn_p5 = gr.Button("升调 +5", size="sm")
                            p_btn_p12 = gr.Button("升八度 +12", size="sm")

                        sing_inst_db = gr.Slider(-6.0, 6.0, value=0.0, step=0.5, label="伴奏音量微调 (dB)")

                        with gr.Accordion("高级防换气电音参数（默认已设为实测推荐值）", open=False):
                            with gr.Row():
                                sing_f0 = gr.Dropdown(choices=["rmvpe", "fcpe"], value=cfg["defaults"]["f0_method"], label="音高提取算法（推荐 rmvpe）")
                                sing_deess = gr.Checkbox(value=True, label="开启 3.5/5.5/8kHz 齿音柔化 EQ")
                            with gr.Row():
                                sing_ve = gr.Slider(0.0, 1.0, value=cfg["defaults"]["singing"]["volume_envelope"], step=0.05, label="音量包络混合")
                                sing_protect = gr.Slider(0.0, 0.5, value=cfg["defaults"]["singing"]["protect"], step=0.01, label="清辅音/气声保护")
                                sing_idx = gr.Slider(0.0, 1.0, value=cfg["defaults"]["singing"]["index_rate"], step=0.05, label="检索特征比例")

                        with gr.Row():
                            btn_sing = gr.Button("🚀 开始一键翻唱", variant="primary", scale=3)
                            btn_remix = gr.Button("⚡ 快速仅重混（不重跑RVC）", variant="secondary", scale=2)

                    with gr.Column(scale=6):
                        sing_status = gr.Markdown(
                            value=(
                                f"💡 **准备就绪**：每首歌在 `outputs/songs/` 中**仅输出一条最终成品 `<歌名>.mp3`**，所有中间分轨自动隔离在 `_cache_stems/`。\n\n"
                                f"- 当前配置：`{os.path.basename(cfg_file)}` · 已发现 **{len(model_choices)}** 个模型"
                                + (f"\n- 已检测到上次缓存：`{init_session.get('song_name')}`，可直接切换和声策略后点「⚡ 快速仅重混」。" if init_session else "")
                                + (f"\n- 当前过程缓存：`{init_cache_cnt}` 个文件（`{init_cache_mb:.1f} MB`），可随时点下方一键删除释放空间。" if init_cache_cnt > 0 else "")
                            ),
                            elem_classes=["status-card"],
                        )
                        out_mix = gr.Audio(**_audio_kwargs(label="🎧 最终成品 (<歌名>.mp3)", type="filepath"))
                        with gr.Row():
                            btn_open_songs = gr.Button("📂 打开翻唱成品文件夹", size="sm")
                            btn_clear_cache = gr.Button("🗑️ 一键删除所有过程文件 (_cache_stems)", variant="stop", size="sm")
                        sing_log = gr.Textbox(label="运行日志", lines=10, max_lines=16, interactive=False)

                p_btn_m3.click(lambda: -3, outputs=sing_pitch)
                p_btn_0.click(lambda: 0, outputs=sing_pitch)
                p_btn_p5.click(lambda: 5, outputs=sing_pitch)
                p_btn_p12.click(lambda: 12, outputs=sing_pitch)
                btn_open_songs.click(lambda: open_folder_native(out_songs))
                btn_clear_cache.click(fn=handle_clear_stem_cache, outputs=[sing_status, remix_state])

                btn_sing.click(
                    fn=handle_sing_cover,
                    inputs=[
                        song_file, vocals_file, inst_file,
                        sing_model, sing_sep_mode, sing_dereverb, sing_backing_mode, sing_backing_db,
                        sing_pitch, sing_inst_db,
                        sing_f0, sing_ve, sing_protect, sing_idx, sing_deess,
                        remix_state,
                    ],
                    outputs=[out_mix, sing_status, sing_log, remix_state],
                )
                btn_remix.click(
                    fn=handle_fast_remix,
                    inputs=[sing_backing_mode, sing_backing_db, sing_inst_db, sing_deess, remix_state],
                    outputs=[out_mix, sing_status, sing_log, remix_state],
                )

            # TAB 2: SPEECH VOICE CONVERSION
            with gr.Tab("🗣️ 语音变声"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        sp_input = gr.Audio(
                            sources=["upload", "microphone"],
                            type="filepath",
                            label="拖入语音文件 或 点击麦克风直接录音",
                        )
                        sp_model = gr.Dropdown(choices=model_choices, value=default_model, label="选择 RVC 音色模型")
                        sp_pitch = gr.Slider(-12, 12, value=0, step=1, label="升降调（半音）")
                        with gr.Row():
                            sp_p0 = gr.Button("原调 0", size="sm")
                            sp_p3 = gr.Button("微调 +3", size="sm")
                            sp_p10 = gr.Button("跨音域 +10", size="sm")
                            sp_p12 = gr.Button("升八度 +12", size="sm")
                        with gr.Accordion("高级参数", open=False):
                            sp_f0 = gr.Dropdown(choices=["rmvpe", "fcpe"], value=cfg["defaults"]["f0_method"], label="音高算法")
                            with gr.Row():
                                sp_ve = gr.Slider(0.0, 1.0, value=cfg["defaults"]["speech"]["volume_envelope"], step=0.05, label="音量包络混合")
                                sp_protect = gr.Slider(0.0, 0.5, value=cfg["defaults"]["speech"]["protect"], step=0.01, label="清辅音保护")
                                sp_idx = gr.Slider(0.0, 1.0, value=cfg["defaults"]["speech"]["index_rate"], step=0.05, label="检索比例")
                        btn_speech = gr.Button("✨ 开始语音变声", variant="primary")

                    with gr.Column(scale=6):
                        sp_status = gr.Markdown(
                            value="💡 **准备就绪**：上传一段语音或使用浏览器麦克风录音，即可转换为目标 RVC 音色。",
                            elem_classes=["status-card"],
                        )
                        sp_out_mp3 = gr.Audio(**_audio_kwargs(label="🎧 响度规范化试听版 (256k MP3)", type="filepath"))
                        sp_out_wav = gr.Audio(**_audio_kwargs(label="💎 无损原始输出版 (WAV)", type="filepath"))
                        btn_open_speech = gr.Button("📂 打开变声输出文件夹", size="sm")
                        sp_log = gr.Textbox(label="运行日志", lines=5, max_lines=10, interactive=False)

                sp_p0.click(lambda: 0, outputs=sp_pitch)
                sp_p3.click(lambda: 3, outputs=sp_pitch)
                sp_p10.click(lambda: 10, outputs=sp_pitch)
                sp_p12.click(lambda: 12, outputs=sp_pitch)
                btn_open_speech.click(lambda: open_folder_native(out_speech))
                btn_speech.click(
                    fn=handle_speech_vc,
                    inputs=[sp_input, sp_model, sp_pitch, sp_f0, sp_ve, sp_protect, sp_idx],
                    outputs=[sp_out_mp3, sp_out_wav, sp_status, sp_log],
                )

            # TAB 3: COSYVOICE3 ZERO-SHOT TTS
            with gr.Tab("✍️ 文字合成语音"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        tts_text = gr.Textbox(
                            label="输入要合成的文本（支持长文本自动按句切分，建议句末带实标点）",
                            placeholder="在这里输入要合成的中文或中英混合文本...",
                            lines=6,
                        )
                        with gr.Row():
                            tts_ex1 = gr.Button("📝 示例：平稳日常", size="sm")
                            tts_ex2 = gr.Button("📝 示例：明亮叙述", size="sm")
                            tts_ex3 = gr.Button("📝 示例：抒情散文", size="sm")
                        with gr.Row():
                            tts_speed = gr.Slider(0.80, 1.25, value=1.00, step=0.05, label="语速倍率")
                            tts_seed = gr.Number(value=-1, precision=0, label="Seed（-1 随机）")
                            tts_pause = gr.Slider(0, 500, value=180, step=20, label="句间停顿 (ms)")
                        tts_apply_rvc = gr.Checkbox(value=False, label="✨ 合成后叠加 RVC 二次润色（可选）")
                        tts_rvc_model = gr.Dropdown(choices=model_choices, value=default_model, label="二次润色使用的 RVC 模型")
                        with gr.Accordion("参考音频设置（默认读取 config.yaml）", open=False):
                            tts_ref_audio = gr.Textbox(value=cfg["reference"]["audio"], label="参考音频 WAV 路径")
                            tts_ref_text = gr.Textbox(value=cfg["reference"]["text"], lines=2, label="参考音频逐字台词")
                        btn_tts = gr.Button("🔊 生成语音 (Fun-CosyVoice3-0.5B)", variant="primary")

                    with gr.Column(scale=6):
                        tts_status = gr.Markdown(
                            value=(
                                "💡 **准备就绪**：调用本地开源 `Fun-CosyVoice3-0.5B` 执行零样本语音合成，并自动计算 **CAM++ 声纹相似度**与收尾质检。\n\n"
                                "请确保参考音频为您本人或已获明确授权的声音。"
                            ),
                            elem_classes=["status-card"],
                        )
                        tts_out_wav = gr.Audio(**_audio_kwargs(label="🎧 CosyVoice3 合成语音 (24kHz WAV)", type="filepath"))
                        tts_out_rvc = gr.Audio(**_audio_kwargs(label="✨ RVC 二次润色对比版", type="filepath"))
                        btn_open_tts = gr.Button("📂 打开文字合成输出文件夹", size="sm")
                        tts_log = gr.Textbox(label="运行日志", lines=6, max_lines=12, interactive=False)

                tts_ex1.click(lambda: TTS_PRESETS["calm"], outputs=tts_text)
                tts_ex2.click(lambda: TTS_PRESETS["bright"], outputs=tts_text)
                tts_ex3.click(lambda: TTS_PRESETS["lyrical"], outputs=tts_text)
                btn_open_tts.click(lambda: open_folder_native(out_tts))
                btn_tts.click(
                    fn=handle_tts_synth,
                    inputs=[
                        tts_text, tts_speed, tts_seed, tts_pause,
                        tts_apply_rvc, tts_rvc_model, tts_ref_audio, tts_ref_text,
                    ],
                    outputs=[tts_out_wav, tts_out_rvc, tts_status, tts_log],
                )

            # TAB 4: LOCAL LIBRARY BROWSER
            with gr.Tab("📚 本地成品库"):
                with gr.Row():
                    lib_cat = gr.Dropdown(
                        choices=list(library_categories.keys()),
                        value=default_cat,
                        label="选择曲库 / 输出目录",
                        scale=3,
                    )
                    lib_file = gr.Dropdown(
                        choices=init_files,
                        value=init_file_val,
                        label="选择曲目 / 文件",
                        scale=4,
                    )
                with gr.Row():
                    btn_prev = gr.Button("⏮ 上一首", size="sm")
                    btn_next = gr.Button("⏭ 下一首", size="sm")
                    btn_refresh = gr.Button("🔄 刷新列表", size="sm")
                    btn_open_lib = gr.Button("📂 打开当前目录", size="sm")

                lib_player = gr.Audio(**_audio_kwargs(value=init_audio_path, label="🎧 在线试听 / 下载", type="filepath"))
                lib_meta = gr.Markdown(value=init_meta, elem_classes=["status-card"])

                lib_cat.change(handle_library_category, inputs=lib_cat, outputs=[lib_file, lib_player, lib_meta])
                lib_file.change(handle_library_select, inputs=[lib_cat, lib_file], outputs=[lib_player, lib_meta])
                btn_refresh.click(handle_library_category, inputs=lib_cat, outputs=[lib_file, lib_player, lib_meta])
                btn_prev.click(lambda c, f: handle_library_step(c, f, -1), inputs=[lib_cat, lib_file], outputs=[lib_file, lib_player, lib_meta])
                btn_next.click(lambda c, f: handle_library_step(c, f, 1), inputs=[lib_cat, lib_file], outputs=[lib_file, lib_player, lib_meta])
                btn_open_lib.click(lambda c: open_folder_native(library_categories.get(c, out_songs)), inputs=lib_cat)

        btn_refresh_models.click(fn=refresh_models, outputs=[sing_model, sp_model, tts_rvc_model])

    return demo


def find_free_port(host: str, preferred: int, span: int = 16) -> int:
    for port in range(preferred, preferred + span):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return preferred


def _open_browser_when_ready(url: str, timeout_s: float = 30.0):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with opener.open(url, timeout=1.5) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(0.35)
    try:
        if sys.platform == "win32":
            os.startfile(url)
        else:
            webbrowser.open(url)
    except Exception:
        try:
            webbrowser.open(url)
        except Exception:
            pass


def main():
    ap = argparse.ArgumentParser(description="Open-Music Studio Gradio Web Console")
    ap.add_argument("--config", default="", help="Path to config.yaml")
    ap.add_argument("--host", default="", help="Bind host (defaults to config.yaml)")
    ap.add_argument("--port", type=int, default=0, help="Bind port (defaults to config.yaml)")
    ap.add_argument("--inbrowser", action="store_true", help="Automatically open default browser")
    ap.add_argument("--no-browser", action="store_true", help="Do not open browser")
    args = ap.parse_args()

    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"

    cfg = load_config(args.config)
    host = args.host or cfg["server"]["host"]
    preferred_port = args.port if args.port > 0 else cfg["server"]["port"]
    port = find_free_port(host, preferred_port)
    url = f"http://{host}:{port}"
    want_browser = args.inbrowser and not args.no_browser

    allowed = list({
        REPO_ROOT,
        cfg["paths"]["models_dir"],
        cfg["paths"]["out_songs_dir"],
        cfg["paths"]["out_speech_dir"],
        cfg["paths"]["out_tts_dir"],
        cfg["paths"]["album_mix_dir"],
        cfg["paths"]["album_acappella_dir"],
        os.path.dirname(cfg["reference"]["audio"]) if cfg["reference"]["audio"] else REPO_ROOT,
    })

    print("=" * 64, flush=True)
    print("  Open-Music Studio - Local Visual Web Console", flush=True)
    print(f"  Config: {os.path.basename(cfg['config_file'])}", flush=True)
    print(f"  URL:    {url}", flush=True)
    print(f"  Models: {len(discover_models(cfg['paths']['models_dir']))} discovered", flush=True)
    print("=" * 64, flush=True)

    if want_browser:
        threading.Thread(target=_open_browser_when_ready, args=(url,), daemon=True).start()

    demo = build_app(cfg)
    demo.queue(default_concurrency_limit=2)

    launch_kwargs = {
        "server_name": host,
        "server_port": port,
        "inbrowser": False,
        "allowed_paths": allowed,
        "show_error": True,
    }
    if GRADIO_MAJOR >= 6:
        launch_kwargs["theme"] = gr.themes.Soft(primary_hue="rose", secondary_hue="amber", neutral_hue="slate")
        launch_kwargs["css"] = CUSTOM_CSS

    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
