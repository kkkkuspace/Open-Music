# -*- coding: utf-8 -*-
"""One-click local RVC singing cover (2-stem / 3-stem) & fast CPU remix pipeline.

Features:
  - 3-stem vocal layering (`--sep-mode roformer3`):
      BS-RoFormer ep317 -> all_vocals + pure instrumental
      Mel-Band RoFormer Karaoke -> lead_vocals + backing_vocals (harmonies)
  - Optional gentle De-Reverb (`--dereverb`) on lead vocals before RVC
  - 3 backing vocal strategies (`--backing-mode`):
      keep    (Plan A, recommended): Mix softened original harmonies (-4 dB) behind RVC lead
      remove  (Plan B, pure solo)  : Discard harmonies completely (RVC lead + pure inst only)
      convert (Plan C, full RVC)   : Convert backing vocals via RVC too, tucked behind lead
  - Anti-breath-artifact conditioning: 75 Hz HPF + -44 dB soft gate + RMVPE + ve=0.25 + protect=0.33
  - 8 GB VRAM-safe sliding window (22s) + automatic CUDA OOM retry (14s)
  - Strict single-file output: strictly ONE finished `<song>.mp3` per song in `outputs/songs/`;
    all intermediate process stems live in isolated `_cache_stems/` for fast CPU remix & one-click cleanup.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import numpy as np
import soundfile as sf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from studio.config_loader import load_config

SEP_WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "separate_stems.py")


def safe_name(s: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "_", (s or "").strip()) or "song"


def run_cmd(cmd: list, env=None):
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd[:4])}\n{res.stderr[-800:]}")
    return res.stderr


def discover_default_model(models_dir: str) -> tuple:
    if not models_dir or not os.path.isdir(models_dir):
        raise FileNotFoundError(f"Models directory not found: {models_dir}. Place your .pth and .index files there.")
    for root, _, files in os.walk(models_dir):
        pths = sorted([f for f in files if f.lower().endswith(".pth")])
        if pths:
            pick = next((f for f in pths if "recommended" in f.lower()), pths[0])
            idxs = sorted([f for f in files if f.lower().endswith(".index")])
            return os.path.join(root, pick), (os.path.join(root, idxs[0]) if idxs else "")
    raise FileNotFoundError(f"No .pth RVC model found under {models_dir}. Provide --model-pth or place models in models/.")


def resolve_model(models_dir: str, model_pth: str = "", model_index: str = "") -> tuple:
    if model_pth:
        if not os.path.isfile(model_pth):
            raise FileNotFoundError(f"Model .pth not found: {model_pth}")
        idx = model_index if (model_index and os.path.isfile(model_index)) else ""
        if not idx:
            d = os.path.dirname(model_pth)
            idxs = sorted([f for f in os.listdir(d) if f.lower().endswith(".index")]) if os.path.isdir(d) else []
            if idxs:
                idx = os.path.join(d, idxs[0])
        return model_pth, idx
    return discover_default_model(models_dir)


def separate_audio(
    ffmpeg: str,
    sep_py: str,
    cfg_file: str,
    src_media: str,
    work_dir: str,
    sep_mode: str = "roformer3",
    dereverb: bool = False,
) -> tuple:
    """Extract 44.1 kHz stereo WAV (-1.5 dB anti-clip) -> run separate_stems.py subprocess."""
    pre_wav = os.path.join(work_dir, "input_pre.wav")
    run_cmd([
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", src_media, "-ac", "2", "-ar", "44100",
        "-af", "volume=-1.5dB", "-c:a", "pcm_s16le", pre_wav,
    ])
    sep_out = os.path.join(work_dir, "sep_out")
    os.makedirs(sep_out, exist_ok=True)

    cmd = [sep_py, SEP_WORKER, "--config", cfg_file, "--input", pre_wav, "--outdir", sep_out, "--mode", sep_mode]
    if dereverb:
        cmd.append("--dereverb")

    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=env, bufsize=1,
    )
    parsed = None
    tail_lines = []
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip("\r\n")
        if line.startswith("RESULT_JSON:"):
            parsed = json.loads(line[len("RESULT_JSON:"):])
            continue
        if line.strip():
            tail_lines.append(line)
            print(line, flush=True)
    rc = proc.wait()
    if rc != 0 or not parsed:
        raise RuntimeError(f"Stem separation failed (rc={rc}):\n" + "\n".join(tail_lines[-20:]))

    return parsed["lead_wav"], parsed.get("backing_wav", ""), parsed["inst_wav"]


def master_and_mix(
    ffmpeg: str,
    vc_wav: str,
    inst_wav: str,
    outdir: str,
    work_dir: str,
    song_name: str,
    inst_db: float = 0.0,
    deess: bool = True,
    backing_wav: str = "",
    backing_mode: str = "keep",
    backing_db: float = -4.0,
) -> dict:
    """Render strictly ONE clean finished MP3 (`<song_name>.mp3`) into outdir."""
    if deess:
        vocal_fx = (
            "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            "highpass=f=75,"
            "equalizer=f=3500:t=q:w=1.2:g=-1.0,"
            "equalizer=f=5500:t=q:w=1.2:g=-1.8,"
            "equalizer=f=8000:t=q:w=1.2:g=-1.2,"
            "loudnorm=I=-16:TP=-1.5:LRA=11,"
            "aresample=44100,aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo"
        )
    else:
        vocal_fx = (
            "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            "highpass=f=75,"
            "loudnorm=I=-16:TP=-1.5:LRA=11,"
            "aresample=44100,aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo"
        )

    final_mp3 = os.path.abspath(os.path.join(outdir, f"{song_name}.mp3"))
    dry_norm_wav = os.path.join(work_dir, "vocal_norm.wav")
    run_cmd([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", vc_wav, "-af", vocal_fx, "-c:a", "pcm_f32le", dry_norm_wav])

    use_backing = bool(backing_wav and os.path.isfile(backing_wav) and backing_mode != "remove")
    out_info = {
        "final_mp3": final_mp3,
        "mix_mp3": final_mp3,
        "inst_gain": 0.0,
        "backing_used": use_backing,
        "backing_mode": backing_mode if (backing_wav and os.path.isfile(backing_wav)) else "none",
        "backing_db": round(float(backing_db), 1),
    }

    if inst_wav and os.path.isfile(inst_wav):
        iw, _ = sf.read(inst_wav, dtype="float32")
        i_rms = float(20.0 * np.log10(np.sqrt(np.mean(iw ** 2)) + 1e-9))
        base_gain = float(np.clip(10 ** ((-18.0 - i_rms) / 20.0), 0.68, 1.05))
        offset_mul = float(10 ** (np.clip(inst_db, -10.0, 10.0) / 20.0))
        inst_gain = float(np.clip(base_gain * offset_mul, 0.25, 2.00))
        out_info["inst_gain"] = round(inst_gain, 3)

        backing_gain = 0.0
        prepared_backing_wav = ""
        if use_backing:
            backing_gain = float(np.clip(base_gain * (10 ** (np.clip(backing_db, -24.0, 6.0) / 20.0)), 0.03, 1.60))
            prepared_backing_wav = os.path.join(work_dir, "backing_pre.wav")
            run_cmd([
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", backing_wav,
                "-af", "aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,highpass=f=140,lowpass=f=11000,equalizer=f=3000:t=q:w=1.0:g=-1.8",
                "-c:a", "pcm_f32le", prepared_backing_wav,
            ])

        if prepared_backing_wav and os.path.isfile(prepared_backing_wav):
            fc = (
                f"[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,apad[v];"
                f"[1:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,volume={inst_gain:.3f}[i];"
                f"[2:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,volume={backing_gain:.3f},apad[b];"
                f"[v][i][b]amerge=inputs=3,pan=stereo|c0=c0+c2+c4|c1=c1+c3+c5,volume=-1.6dB,alimiter=limit=0.90:attack=1:release=40,volume=-0.7dB[out]"
            )
            run_cmd([
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-i", dry_norm_wav, "-i", inst_wav, "-i", prepared_backing_wav,
                "-filter_complex", fc, "-map", "[out]", "-c:a", "libmp3lame", "-b:a", "320k", final_mp3,
            ])
        else:
            fc = (
                f"[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,apad[v];"
                f"[1:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,volume={inst_gain:.3f}[i];"
                f"[v][i]amerge=inputs=2,pan=stereo|c0=c0+c2|c1=c1+c3,volume=-1.6dB,alimiter=limit=0.90:attack=1:release=40,volume=-0.7dB[out]"
            )
            run_cmd([
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-i", dry_norm_wav, "-i", inst_wav,
                "-filter_complex", fc, "-map", "[out]", "-c:a", "libmp3lame", "-b:a", "320k", final_mp3,
            ])
    else:
        run_cmd([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", dry_norm_wav, "-c:a", "libmp3lame", "-b:a", "320k", final_mp3])

    return out_info


def run_rvc_with_safe_vram(
    gated_wav: str,
    out_wav: str,
    pth: str,
    idx: str,
    pitch: int,
    f0_method: str,
    index_rate: float,
    volume_envelope: float,
    protect: float,
    embedder: str,
):
    import torch
    from rvc.infer.infer import VoiceConverter

    def _apply_safe_vram_window(converter, tight: bool = False):
        free_gb, total_gb = 8.0, 8.0
        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            free_gb = free_b / (1024 ** 3)
            total_gb = total_b / (1024 ** 3)
            print(f"      GPU free VRAM before RVC: {free_gb:.2f} / {total_gb:.2f} GiB", flush=True)
        if tight:
            converter.config.x_pad, converter.config.x_query, converter.config.x_center, converter.config.x_max = (1, 3, 12, 14)
        elif total_gb <= 9.0 or free_gb < 7.5:
            converter.config.x_pad, converter.config.x_query, converter.config.x_center, converter.config.x_max = (1, 4, 20, 22)

    vc = VoiceConverter()
    _apply_safe_vram_window(vc, tight=False)
    try:
        vc.convert_audio(
            audio_input_path=gated_wav,
            audio_output_path=out_wav,
            model_path=pth,
            index_path=idx,
            pitch=pitch,
            f0_method=f0_method,
            index_rate=index_rate,
            volume_envelope=volume_envelope,
            protect=protect,
            export_format="WAV",
            embedder_model=embedder,
        )
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            print("[WARN] CUDA OOM with standard window; clearing cache and retrying with low-VRAM 14s window...", flush=True)
            vc.cleanup_model()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            vc = VoiceConverter()
            _apply_safe_vram_window(vc, tight=True)
            vc.convert_audio(
                audio_input_path=gated_wav,
                audio_output_path=out_wav,
                model_path=pth,
                index_path=idx,
                pitch=pitch,
                f0_method=f0_method,
                index_rate=index_rate,
                volume_envelope=volume_envelope,
                protect=protect,
                export_format="WAV",
                embedder_model=embedder,
            )
        else:
            raise
    finally:
        vc.cleanup_model()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not os.path.isfile(out_wav) or os.path.getsize(out_wav) < 1024:
        raise RuntimeError(f"RVC inference finished without creating valid vocal file: {out_wav}")


def main():
    ap = argparse.ArgumentParser(description="One-click local RVC singing cover (2-stem / 3-stem) & fast CPU remix")
    ap.add_argument("input", nargs="?", default="", help="Input song (.mp4/.mp3/.wav/.flac/.m4a)")
    ap.add_argument("--config", default="", help="Path to config.yaml")
    ap.add_argument("--vocals", default="", help="Optional pre-separated lead vocals.wav (skips separation)")
    ap.add_argument("--inst", default="", help="Optional pre-separated no_vocals.wav (skips separation)")
    ap.add_argument("--backing-wav", default="", help="Optional pre-separated backing_vocals.wav")
    ap.add_argument("--outdir", default="", help="Final output directory (strictly 1 MP3 per song)")
    ap.add_argument("--cache-dir", default="", help="Isolated directory for intermediate remix stems")
    ap.add_argument("--model-pth", default="", help="Explicit .pth model path")
    ap.add_argument("--model-index", default="", help="Explicit .index path")
    ap.add_argument("--stem-name", default="", help="Override output song filename (without .mp3)")
    ap.add_argument("--sep-mode", choices=["demucs", "roformer2", "roformer3"], default="",
                    help="roformer3 (Lead+Backing+Inst 3-stem) | roformer2 (clean 2-stem) | demucs (fast 2-stem)")
    ap.add_argument("--dereverb", action="store_true", help="Strip baked-in reverb from lead vocals before RVC")
    ap.add_argument("--backing-mode", choices=["keep", "remove", "convert"], default="",
                    help="keep (soft original harmonies) | remove (pure solo) | convert (RVC backing vocals)")
    ap.add_argument("--backing-db", type=float, default=None, help="Backing vocal gain offset in dB (-18..+3)")
    ap.add_argument("--pitch", type=int, default=0, help="Semitone shift (0=original, +12=octave up)")
    ap.add_argument("--f0-method", choices=["rmvpe", "fcpe", "crepe"], default="")
    ap.add_argument("--index-rate", type=float, default=-1.0)
    ap.add_argument("--protect", type=float, default=-1.0)
    ap.add_argument("--volume-envelope", type=float, default=-1.0)
    ap.add_argument("--inst-db", type=float, default=0.0, help="Instrumental volume offset in dB (-6..+6)")
    ap.add_argument("--no-deess", action="store_true", help="Disable gentle 3.5/5.5/8kHz vocal EQ")
    ap.add_argument("--keep-stems", action="store_true", help="Keep intermediate stems in _cache_stems/ for fast remix")
    ap.add_argument("--remix-only", action="store_true", help="Skip separation & RVC; remix cached stems on CPU")
    ap.add_argument("--vc-wav", default="", help="Existing RVC vc.wav path (for --remix-only)")
    ap.add_argument("--keep-temp", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    applio_dir = cfg["engines"]["applio_dir"]
    ffmpeg = cfg["engines"]["ffmpeg"]
    sep_py = cfg["engines"]["separator_python"]
    outdir = args.outdir or cfg["paths"]["out_songs_dir"]
    cache_dir = args.cache_dir or cfg["paths"]["cache_stems_dir"]

    sdef = cfg["defaults"]["singing"]
    sep_mode = args.sep_mode or sdef["sep_mode"]
    backing_mode = args.backing_mode or sdef["backing_mode"]
    backing_db = args.backing_db if args.backing_db is not None else sdef["backing_db"]
    f0_method = args.f0_method or cfg["defaults"]["f0_method"]
    embedder = cfg["defaults"]["embedder_model"]
    index_rate = args.index_rate if args.index_rate >= 0 else sdef["index_rate"]
    protect = args.protect if args.protect >= 0 else sdef["protect"]
    volume_envelope = args.volume_envelope if args.volume_envelope >= 0 else sdef["volume_envelope"]

    os.makedirs(outdir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    t0 = time.time()

    if args.remix_only:
        if not args.vc_wav or not os.path.isfile(args.vc_wav):
            ap.error("--remix-only requires an existing --vc-wav")
        vc_wav = os.path.abspath(args.vc_wav)
        inst_wav = os.path.abspath(args.inst) if (args.inst and os.path.isfile(args.inst)) else ""
        b_wav = os.path.abspath(args.backing_wav) if (args.backing_wav and os.path.isfile(args.backing_wav)) else ""
        base_stem = safe_name(args.stem_name or re.sub(r"_vc$", "", os.path.splitext(os.path.basename(vc_wav))[0]))
        work_dir = os.path.join(cache_dir, f"_remix_{base_stem}_{int(time.time())}")
        os.makedirs(work_dir, exist_ok=True)
        try:
            print(
                f"[Remix] Re-mastering '{base_stem}.mp3' (inst_db={args.inst_db:+.1f}dB, "
                f"backing={backing_mode}@{backing_db:+.1f}dB)...",
                flush=True,
            )
            mix_res = master_and_mix(
                ffmpeg=ffmpeg,
                vc_wav=vc_wav,
                inst_wav=inst_wav,
                outdir=outdir,
                work_dir=work_dir,
                song_name=base_stem,
                inst_db=args.inst_db,
                deess=(not args.no_deess),
                backing_wav=b_wav,
                backing_mode=backing_mode,
                backing_db=backing_db,
            )
            elapsed = round(time.time() - t0, 1)
            payload = {
                "mode": "remix",
                "song_name": base_stem,
                "vc_wav": vc_wav,
                "inst_wav": inst_wav,
                "backing_wav": b_wav,
                "elapsed_s": elapsed,
                **mix_res,
            }
            print(f"DONE remix in {elapsed:.1f}s! Output: {mix_res['final_mp3']}", flush=True)
            print("RESULT_JSON:" + json.dumps(payload, ensure_ascii=False), flush=True)
            return
        finally:
            if not args.keep_temp:
                shutil.rmtree(work_dir, ignore_errors=True)

    if not args.input and not args.vocals:
        ap.error("Provide an input audio/video file, or --vocals + --inst")
    if not applio_dir or not os.path.isdir(applio_dir):
        raise FileNotFoundError(f"Applio directory not found: {applio_dir}. Please configure engines.applio_dir in config.yaml.")

    os.environ["APPLIO_LOGS_DIR"] = cfg["paths"]["logs_dir"]
    os.environ["APPLIO_ROOT"] = applio_dir
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.chdir(applio_dir)
    if applio_dir not in sys.path:
        sys.path.insert(0, applio_dir)

    stem_name = safe_name(args.stem_name or os.path.splitext(os.path.basename(args.input or args.vocals))[0])
    pth, idx = resolve_model(cfg["paths"]["models_dir"], args.model_pth, args.model_index)

    work_dir = os.path.join(cache_dir, f"_work_{stem_name}_{int(time.time())}")
    os.makedirs(work_dir, exist_ok=True)

    try:
        saved_vc_wav = ""
        saved_inst_wav = ""
        saved_backing_wav = ""
        saved_backing_vc_wav = ""
        pending_inst_copy = ""
        pending_backing_copy = ""

        if args.vocals:
            vocals_wav = args.vocals
            inst_wav = args.inst
            backing_wav = args.backing_wav
            if inst_wav and os.path.isfile(inst_wav):
                saved_inst_wav = os.path.abspath(inst_wav)
            if backing_wav and os.path.isfile(backing_wav):
                saved_backing_wav = os.path.abspath(backing_wav)
        else:
            vocals_wav, backing_wav, inst_wav = separate_audio(
                ffmpeg, sep_py, cfg["config_file"], args.input, work_dir,
                sep_mode=sep_mode, dereverb=args.dereverb,
            )
            if args.keep_stems and inst_wav and os.path.isfile(inst_wav):
                pending_inst_copy = inst_wav
            if args.keep_stems and backing_wav and os.path.isfile(backing_wav):
                pending_backing_copy = backing_wav

        # Step 2: Gentle 75 Hz HPF + -44 dB sub-floor gate on Lead Vocals (preserves natural breaths!)
        print("[2/4] Conditioning lead vocal stem (75Hz HPF + gentle sub-floor gate)...", flush=True)
        gated_wav = os.path.join(work_dir, "vocal_in.wav")
        run_cmd([
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", vocals_wav, "-ac", "1", "-ar", "32000",
            "-af", "highpass=f=75,agate=threshold=0.0063:ratio=2.5:attack=15:release=250",
            "-c:a", "pcm_s16le", gated_wav,
        ])

        # Step 3: RVC voice conversion on Lead Vocals (intermediate WAV isolated in cache_dir or work_dir)
        vc_wav = (
            os.path.abspath(os.path.join(cache_dir, f"{stem_name}_vc.wav"))
            if args.keep_stems else os.path.join(work_dir, "lead_vc.wav")
        )
        print(f"[3/4] Converting lead vocals via {os.path.basename(pth)} (pitch={args.pitch}, f0={f0_method})...", flush=True)
        run_rvc_with_safe_vram(
            gated_wav=gated_wav, out_wav=vc_wav, pth=pth, idx=idx,
            pitch=args.pitch, f0_method=f0_method,
            index_rate=index_rate, volume_envelope=volume_envelope,
            protect=protect, embedder=embedder,
        )
        if args.keep_stems:
            saved_vc_wav = vc_wav

        if pending_inst_copy and os.path.isfile(pending_inst_copy):
            saved_inst_wav = os.path.abspath(os.path.join(cache_dir, f"{stem_name}_no_vocals.wav"))
            shutil.copy2(pending_inst_copy, saved_inst_wav)
            inst_wav = saved_inst_wav
        if pending_backing_copy and os.path.isfile(pending_backing_copy):
            saved_backing_wav = os.path.abspath(os.path.join(cache_dir, f"{stem_name}_backing_vocals.wav"))
            shutil.copy2(pending_backing_copy, saved_backing_wav)
            backing_wav = saved_backing_wav

        active_backing_for_mix = backing_wav
        if backing_mode == "convert" and backing_wav and os.path.isfile(backing_wav):
            print("[3/4] Plan C: Converting backing vocals (harmonies) via RVC...", flush=True)
            gated_bk = os.path.join(work_dir, "backing_in.wav")
            run_cmd([
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-i", backing_wav, "-ac", "1", "-ar", "32000",
                "-af", "highpass=f=120,agate=threshold=0.008:ratio=2.5:attack=15:release=250",
                "-c:a", "pcm_s16le", gated_bk,
            ])
            bk_vc_path = (
                os.path.abspath(os.path.join(cache_dir, f"{stem_name}_backing_vc.wav"))
                if args.keep_stems else os.path.join(work_dir, "backing_vc.wav")
            )
            run_rvc_with_safe_vram(
                gated_wav=gated_bk, out_wav=bk_vc_path, pth=pth, idx=idx,
                pitch=args.pitch, f0_method=f0_method,
                index_rate=min(0.35, index_rate),
                volume_envelope=volume_envelope,
                protect=max(0.45, protect),
                embedder=embedder,
            )
            if args.keep_stems:
                saved_backing_vc_wav = bk_vc_path
            active_backing_for_mix = bk_vc_path

        # Step 4: Render strictly ONE clean finished MP3 (`<stem_name>.mp3`) in outdir
        print(f"[4/4] Exporting single finished MP3: {stem_name}.mp3...", flush=True)
        mix_res = master_and_mix(
            ffmpeg=ffmpeg,
            vc_wav=vc_wav,
            inst_wav=inst_wav,
            outdir=outdir,
            work_dir=work_dir,
            song_name=stem_name,
            inst_db=args.inst_db,
            deess=(not args.no_deess),
            backing_wav=active_backing_for_mix,
            backing_mode=backing_mode,
            backing_db=backing_db,
        )

        elapsed = round(time.time() - t0, 1)
        payload = {
            "mode": "full",
            "sep_mode": sep_mode,
            "dereverb": bool(args.dereverb),
            "song_name": stem_name,
            "model_name": os.path.basename(pth),
            "pitch": args.pitch,
            "f0_method": f0_method,
            "vc_wav": saved_vc_wav,
            "inst_wav": saved_inst_wav,
            "backing_wav": saved_backing_wav,
            "backing_vc_wav": saved_backing_vc_wav,
            "elapsed_s": elapsed,
            **mix_res,
        }
        print(f"\nDONE in {elapsed:.1f}s! Single output: {mix_res['final_mp3']}", flush=True)
        print("RESULT_JSON:" + json.dumps(payload, ensure_ascii=False), flush=True)
    finally:
        if not args.keep_temp:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
