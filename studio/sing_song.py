# -*- coding: utf-8 -*-
"""One-click local singing cover & fast CPU remix pipeline for RVC models.

Flow:
  Any audio/video (.mp4/.mp3/.wav/.flac/.m4a)
    -> FFmpeg stereo pre-attenuation (-1.5 dB anti-clip)
    -> Local Demucs (htdemucs) vocal/instrumental separation (skip if --vocals & --inst given)
    -> Gentle 75 Hz high-pass + -44 dB sub-floor gate (preserves natural breaths!)
    -> Applio RVC inference (rmvpe, volume_envelope=0.25, protect=0.33, index_rate=0.40)
       with 8 GB VRAM-safe sliding window + automatic CUDA OOM retry
    -> Outputs acappella MP3 + dry mix MP3 + Abbey-Road breath-ducked Studio Plate Reverb MP3 (320k)

Also supports `--remix-only --vc-wav <vc.wav> --inst <no_vocals.wav>` to re-render
Studio Plate Reverb & backing balance on CPU without re-running Demucs or RVC.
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
from scipy import signal

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from studio.config_loader import load_config


def safe_name(s: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "_", (s or "").strip()) or "song"


def run_cmd(cmd: list, env=None):
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd[:4])}\n{res.stderr[-800:]}")
    return res.stderr


def make_studio_plate_ir(sr: int = 44100, rt60: float = 1.15, predelay_ms: float = 18.0, seed: int = 42) -> np.ndarray:
    """Synthesize a clean Abbey-Road band-limited (420-5400 Hz) stereo plate IR."""
    rng = np.random.default_rng(seed)
    n_pre = int(sr * predelay_ms / 1000.0)
    n_tail = int(sr * rt60 * 1.15)
    n_tot = n_pre + n_tail
    ir = np.zeros((n_tot, 2), dtype=np.float32)
    for t_s, gl, gr in [
        (0.018, 0.38, 0.25), (0.024, 0.22, 0.35), (0.031, -0.28, 0.20),
        (0.039, 0.18, -0.26), (0.048, -0.16, 0.19), (0.056, 0.14, -0.14),
    ]:
        idx = int(t_s * sr)
        if idx < n_tot:
            ir[idx, 0] += gl
            ir[idx, 1] += gr
    t = np.arange(n_tail, dtype=np.float32) / sr
    atk = np.minimum(1.0, t / 0.025)
    d_main = np.exp(-6.908 * t / rt60) * atk
    d_hi = np.exp(-6.908 * t / (rt60 * 0.55)) * atk
    sos_lp = signal.butter(2, 2200.0, btype="lowpass", fs=sr, output="sos")
    sos_bp = signal.butter(2, [2200.0, 5200.0], btype="bandpass", fs=sr, output="sos")
    sos_ab = signal.butter(3, [420.0, 5400.0], btype="bandpass", fs=sr, output="sos")
    for ch in range(2):
        n = rng.standard_normal(n_tail).astype(np.float32)
        ir[n_pre:, ch] += (signal.sosfilt(sos_lp, n) * d_main + signal.sosfilt(sos_bp, n) * d_hi * 0.65) * 0.18
        ir[:, ch] = signal.sosfiltfilt(sos_ab, ir[:, ch]).astype(np.float32)
        ir[:, ch] /= float(np.sqrt(np.sum(ir[:, ch] ** 2) + 1e-12))
    return ir


def discover_default_model(models_dir: str) -> tuple:
    """Pick the first available .pth and sibling .index under models_dir."""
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


def separate_demucs(ffmpeg: str, demucs_py: str, demucs_model: str, src_media: str, work_dir: str) -> tuple:
    """Extract 44.1 kHz stereo WAV (-1.5 dB anti-clip) -> run local Demucs."""
    pre_wav = os.path.join(work_dir, "input_pre.wav")
    run_cmd([
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", src_media, "-ac", "2", "-ar", "44100",
        "-af", "volume=-1.5dB", "-c:a", "pcm_s16le", pre_wav,
    ])
    demucs_out = os.path.join(work_dir, "demucs_out")
    os.makedirs(demucs_out, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("TORCH_HOME", os.path.join(os.path.expanduser("~"), ".cache", "torch"))
    print(f"[1/4] Separating vocals & backing via local Demucs ({demucs_model})...", flush=True)
    run_cmd([
        demucs_py, "-m", "demucs", "--two-stems=vocals", "-n", demucs_model,
        "-o", demucs_out, pre_wav,
    ], env=env)
    stem_dir = os.path.join(demucs_out, demucs_model, "input_pre")
    return os.path.join(stem_dir, "vocals.wav"), os.path.join(stem_dir, "no_vocals.wav")


def master_and_mix(
    ffmpeg: str,
    vc_wav: str,
    inst_wav: str,
    outdir: str,
    work_dir: str,
    prefix: str,
    style: str = "ballad",
    reverb_wet: float = -1.0,
    reverb_rt60: float = -1.0,
    inst_db: float = 0.0,
    deess: bool = True,
) -> dict:
    """Render acappella MP3, dry mix MP3, and breath-ducked Studio Plate Reverb mix MP3."""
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

    acc_mp3 = os.path.join(outdir, f"{prefix}_acappella.mp3")
    dry_norm_wav = os.path.join(work_dir, "vocal_norm.wav")
    run_cmd([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", vc_wav, "-af", vocal_fx, "-c:a", "pcm_f32le", dry_norm_wav])
    run_cmd([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", dry_norm_wav, "-c:a", "libmp3lame", "-b:a", "320k", acc_mp3])

    out_info = {
        "acappella_mp3": os.path.abspath(acc_mp3),
        "dry_mix_mp3": "",
        "studio_mix_mp3": "",
        "reverb_wet": 0.0,
        "reverb_rt60": 0.0,
        "inst_gain": 0.0,
    }

    if inst_wav and os.path.isfile(inst_wav):
        iw, _ = sf.read(inst_wav, dtype="float32")
        i_rms = float(20.0 * np.log10(np.sqrt(np.mean(iw ** 2)) + 1e-9))
        base_gain = float(np.clip(10 ** ((-18.0 - i_rms) / 20.0), 0.68, 1.05))
        offset_mul = float(10 ** (np.clip(inst_db, -10.0, 10.0) / 20.0))
        inst_gain = float(np.clip(base_gain * offset_mul, 0.25, 2.00))
        out_info["inst_gain"] = round(inst_gain, 3)

        # Dry mix (explicit matching fltp/44100/stereo formats for full FFmpeg version compatibility)
        dry_mix_mp3 = os.path.join(outdir, f"{prefix}_mix_dry.mp3")
        fc_dry = (
            f"[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,apad[v];"
            f"[1:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,volume={inst_gain:.3f}[i];"
            f"[v][i]amerge=inputs=2,pan=stereo|c0=c0+c2|c1=c1+c3,volume=-1.6dB,alimiter=limit=0.90:attack=1:release=40,volume=-0.7dB[out]"
        )
        run_cmd([
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", dry_norm_wav, "-i", inst_wav,
            "-filter_complex", fc_dry, "-map", "[out]", "-c:a", "libmp3lame", "-b:a", "320k", dry_mix_mp3,
        ])
        out_info["dry_mix_mp3"] = os.path.abspath(dry_mix_mp3)

        if style == "dry":
            wet_g, rt60, predelay = 0.0, 0.0, 15.0
        else:
            default_rt60 = 0.85 if style == "upbeat" else 1.20
            default_wet = 0.14 if style == "upbeat" else 0.19
            predelay = 15.0 if style == "upbeat" else 18.0
            rt60 = float(reverb_rt60) if reverb_rt60 > 0 else default_rt60
            wet_g = float(np.clip(reverb_wet, 0.0, 0.45)) if reverb_wet >= 0 else default_wet

        out_info["reverb_wet"] = round(wet_g, 3)
        out_info["reverb_rt60"] = round(rt60, 2)
        studio_mp3 = os.path.join(outdir, f"{prefix}_mix_studio.mp3")

        if wet_g <= 1e-4:
            shutil.copy2(dry_mix_mp3, studio_mp3)
        else:
            dry, sr = sf.read(dry_norm_wav, dtype="float32")
            if dry.ndim == 1:
                dry = np.stack([dry, dry], axis=1)
            mono = dry.mean(axis=1)
            # Breath-ducked reverb send: attenuate send to 15% on quiet breath regions (-34..-24 dBFS)
            hop = int(sr * 0.01)
            n_frm = (len(mono) + hop - 1) // hop
            env = np.ones(n_frm, dtype=np.float32)
            for i in range(n_frm):
                seg = mono[i * hop: min(len(mono), (i + 1) * hop)]
                db = 20.0 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)
                env[i] = 0.15 if db < -34.0 else (0.15 + 0.85 * (db + 34.0) / 10.0 if db < -24.0 else 1.0)
            env = np.convolve(env, np.ones(7, dtype=np.float32) / 7.0, mode="same")
            env_f = np.pad(np.repeat(env, hop)[:len(mono)], (0, max(0, len(mono) - len(env) * hop)), mode="edge")
            ir = make_studio_plate_ir(sr, rt60=rt60, predelay_ms=predelay)
            v_rev = np.stack([
                dry[:, 0] + wet_g * signal.fftconvolve(mono * env_f, ir[:, 0], mode="full")[:len(mono)],
                dry[:, 1] + wet_g * signal.fftconvolve(mono * env_f, ir[:, 1], mode="full")[:len(mono)],
            ], axis=1).astype(np.float32)
            pk = float(np.max(np.abs(v_rev)) + 1e-9)
            if pk > 0.95:
                v_rev *= 0.95 / pk
            rev_wav = os.path.join(work_dir, "vocal_rev.wav")
            sf.write(rev_wav, v_rev, sr, subtype="FLOAT")

            fc_st = (
                f"[0:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,apad[v];"
                f"[1:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,volume={inst_gain:.3f}[i];"
                f"[v][i]amerge=inputs=2,pan=stereo|c0=c0+c2|c1=c1+c3,volume=-1.4dB,alimiter=limit=0.90:attack=1:release=40,volume=-0.7dB[out]"
            )
            run_cmd([
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", rev_wav, "-i", inst_wav,
                "-filter_complex", fc_st, "-map", "[out]", "-c:a", "libmp3lame", "-b:a", "320k", studio_mp3,
            ])

        out_info["studio_mix_mp3"] = os.path.abspath(studio_mp3)

    return out_info


def main():
    ap = argparse.ArgumentParser(description="One-click local RVC singing cover & fast CPU remix tool")
    ap.add_argument("input", nargs="?", default="", help="Input song (.mp4/.mp3/.wav/.flac/.m4a)")
    ap.add_argument("--config", default="", help="Path to config.yaml")
    ap.add_argument("--vocals", default="", help="Optional pre-separated vocals.wav (skips Demucs)")
    ap.add_argument("--inst", default="", help="Optional pre-separated no_vocals.wav (skips Demucs)")
    ap.add_argument("--outdir", default="", help="Output directory (defaults to config.yaml)")
    ap.add_argument("--model-pth", default="", help="Explicit .pth model path")
    ap.add_argument("--model-index", default="", help="Explicit .index path")
    ap.add_argument("--model-tag", default="", help="Short model tag used in output filenames")
    ap.add_argument("--stem-name", default="", help="Override output filename stem")
    ap.add_argument("--pitch", type=int, default=0, help="Semitone shift (0=original, +12=octave up)")
    ap.add_argument("--f0-method", choices=["rmvpe", "fcpe", "crepe"], default="")
    ap.add_argument("--index-rate", type=float, default=-1.0)
    ap.add_argument("--protect", type=float, default=-1.0)
    ap.add_argument("--volume-envelope", type=float, default=-1.0)
    ap.add_argument("--style", choices=["ballad", "upbeat", "dry"], default="")
    ap.add_argument("--reverb-wet", type=float, default=-1.0, help="Manual reverb wet gain (0..0.40; -1=auto)")
    ap.add_argument("--reverb-rt60", type=float, default=-1.0, help="Manual reverb RT60 in s (-1=auto)")
    ap.add_argument("--inst-db", type=float, default=0.0, help="Backing volume offset in dB (-6..+6)")
    ap.add_argument("--no-deess", action="store_true", help="Disable gentle 3.5/5.5/8kHz vocal EQ")
    ap.add_argument("--keep-stems", action="store_true", help="Save no_vocals.wav after RVC succeeds for fast remix")
    ap.add_argument("--remix-only", action="store_true", help="Skip Demucs & RVC; remix existing --vc-wav & --inst")
    ap.add_argument("--vc-wav", default="", help="Existing RVC vc.wav path (for --remix-only)")
    ap.add_argument("--keep-temp", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    applio_dir = cfg["engines"]["applio_dir"]
    ffmpeg = cfg["engines"]["ffmpeg"]
    demucs_py = cfg["engines"]["demucs_python"]
    demucs_model = cfg["engines"]["demucs_model"]
    outdir = args.outdir or cfg["paths"]["out_songs_dir"]

    sdef = cfg["defaults"]["singing"]
    f0_method = args.f0_method or cfg["defaults"]["f0_method"]
    embedder = cfg["defaults"]["embedder_model"]
    index_rate = args.index_rate if args.index_rate >= 0 else sdef["index_rate"]
    protect = args.protect if args.protect >= 0 else sdef["protect"]
    volume_envelope = args.volume_envelope if args.volume_envelope >= 0 else sdef["volume_envelope"]
    style = args.style or sdef["reverb_style"]

    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()

    if args.remix_only:
        if not args.vc_wav or not os.path.isfile(args.vc_wav):
            ap.error("--remix-only requires an existing --vc-wav")
        vc_wav = os.path.abspath(args.vc_wav)
        inst_wav = os.path.abspath(args.inst) if (args.inst and os.path.isfile(args.inst)) else ""
        base_stem = args.stem_name or safe_name(re.sub(r"_vc$", "", os.path.splitext(os.path.basename(vc_wav))[0]))
        work_dir = os.path.join(outdir, f"_remix_{base_stem}_{int(time.time())}")
        os.makedirs(work_dir, exist_ok=True)
        try:
            print(f"[Remix] Re-mastering '{base_stem}' (style={style}, wet={args.reverb_wet}, inst_db={args.inst_db:+.1f}dB)...", flush=True)
            mix_res = master_and_mix(
                ffmpeg=ffmpeg,
                vc_wav=vc_wav,
                inst_wav=inst_wav,
                outdir=outdir,
                work_dir=work_dir,
                prefix=base_stem,
                style=style,
                reverb_wet=args.reverb_wet,
                reverb_rt60=args.reverb_rt60,
                inst_db=args.inst_db,
                deess=(not args.no_deess),
            )
            elapsed = round(time.time() - t0, 1)
            payload = {
                "mode": "remix",
                "prefix": base_stem,
                "vc_wav": vc_wav,
                "inst_wav": inst_wav,
                "elapsed_s": elapsed,
                **mix_res,
            }
            print(f"DONE remix in {elapsed:.1f}s!", flush=True)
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
    model_tag = safe_name(args.model_tag) if args.model_tag else safe_name(os.path.splitext(os.path.basename(pth))[0])
    prefix = f"{stem_name}_{model_tag}"

    work_dir = os.path.join(outdir, f"_work_{stem_name}_{int(time.time())}")
    os.makedirs(work_dir, exist_ok=True)

    try:
        saved_inst_wav = ""
        pending_inst_copy = ""
        if args.vocals:
            vocals_wav = args.vocals
            inst_wav = args.inst
            if inst_wav and os.path.isfile(inst_wav):
                saved_inst_wav = os.path.abspath(inst_wav)
        else:
            vocals_wav, inst_wav = separate_demucs(ffmpeg, demucs_py, demucs_model, args.input, work_dir)
            if args.keep_stems and inst_wav and os.path.isfile(inst_wav):
                pending_inst_copy = inst_wav

        # Step 2: Gentle 75 Hz HPF + -44 dB sub-floor gate (preserves natural breaths!)
        print("[2/4] Conditioning vocal stem (75Hz HPF + gentle sub-floor gate)...", flush=True)
        gated_wav = os.path.join(work_dir, "vocal_in.wav")
        run_cmd([
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-i", vocals_wav, "-ac", "1", "-ar", "32000",
            "-af", "highpass=f=75,agate=threshold=0.0063:ratio=2.5:attack=15:release=250",
            "-c:a", "pcm_s16le", gated_wav,
        ])

        # Step 3: RVC voice conversion with 8 GB VRAM-safe window & OOM auto-retry
        import torch
        from rvc.infer.infer import VoiceConverter
        vc_wav = os.path.abspath(os.path.join(outdir, f"{prefix}_vc.wav"))
        print(f"[3/4] Converting voice via {os.path.basename(pth)} (pitch={args.pitch}, f0={f0_method})...", flush=True)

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
                audio_output_path=vc_wav,
                model_path=pth,
                index_path=idx,
                pitch=args.pitch,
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
                    audio_output_path=vc_wav,
                    model_path=pth,
                    index_path=idx,
                    pitch=args.pitch,
                    f0_method=f0_method,
                    index_rate=index_rate,
                    volume_envelope=volume_envelope,
                    protect=protect,
                    export_format="WAV",
                    embedder_model=embedder,
                )
            else:
                raise

        if not os.path.isfile(vc_wav) or os.path.getsize(vc_wav) < 1024:
            raise RuntimeError(f"RVC inference finished without creating valid vocal file: {vc_wav}")

        # Persist separated backing stem ONLY after RVC succeeds
        if pending_inst_copy and os.path.isfile(pending_inst_copy):
            saved_inst_wav = os.path.abspath(os.path.join(outdir, f"{stem_name}_no_vocals.wav"))
            shutil.copy2(pending_inst_copy, saved_inst_wav)
            inst_wav = saved_inst_wav

        # Step 4: Master acappella + dry mix + Studio Plate Reverb mix
        print("[4/4] Mastering acappella, dry mix, and Studio Plate Reverb mix...", flush=True)
        mix_res = master_and_mix(
            ffmpeg=ffmpeg,
            vc_wav=vc_wav,
            inst_wav=inst_wav,
            outdir=outdir,
            work_dir=work_dir,
            prefix=prefix,
            style=style,
            reverb_wet=args.reverb_wet,
            reverb_rt60=args.reverb_rt60,
            inst_db=args.inst_db,
            deess=(not args.no_deess),
        )

        elapsed = round(time.time() - t0, 1)
        payload = {
            "mode": "full",
            "prefix": prefix,
            "model_name": os.path.basename(pth),
            "pitch": args.pitch,
            "f0_method": f0_method,
            "vc_wav": vc_wav,
            "inst_wav": saved_inst_wav,
            "elapsed_s": elapsed,
            **mix_res,
        }
        print(f"\nDONE in {elapsed:.1f}s! Outputs saved in: {outdir}", flush=True)
        print("RESULT_JSON:" + json.dumps(payload, ensure_ascii=False), flush=True)
    finally:
        if not args.keep_temp:
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
