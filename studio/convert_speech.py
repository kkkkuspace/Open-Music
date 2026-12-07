# -*- coding: utf-8 -*-
"""One-click speech voice conversion using a local Applio RVC model.
Outputs lossless WAV + loudness-normalized 256k MP3 into outputs/speech/.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from studio.config_loader import load_config


def safe_name(s: str) -> str:
    return re.sub(r'[\\/:*?"<>|]+', "_", (s or "").strip()) or "speech"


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
    if not models_dir or not os.path.isdir(models_dir):
        raise FileNotFoundError(f"Models directory not found: {models_dir}")
    for root, _, files in os.walk(models_dir):
        pths = sorted([f for f in files if f.lower().endswith(".pth")])
        if pths:
            pick = next((f for f in pths if "recommended" in f.lower()), pths[0])
            idxs = sorted([f for f in files if f.lower().endswith(".index")])
            return os.path.join(root, pick), (os.path.join(root, idxs[0]) if idxs else "")
    raise FileNotFoundError(f"No .pth RVC model found under {models_dir}")


def main():
    ap = argparse.ArgumentParser(description="One-click local RVC speech conversion tool")
    ap.add_argument("input", help="Input speech audio (.wav/.mp3/.m4a/.flac/.ogg)")
    ap.add_argument("--config", default="", help="Path to config.yaml")
    ap.add_argument("--outdir", default="", help="Output directory (defaults to config.yaml)")
    ap.add_argument("--model-pth", default="", help="Explicit .pth model path")
    ap.add_argument("--model-index", default="", help="Explicit .index path")
    ap.add_argument("--model-tag", default="", help="Short model tag used in output filenames")
    ap.add_argument("--stem-name", default="", help="Override output filename stem")
    ap.add_argument("--pitch", type=int, default=0, help="Semitone shift (0=same register, +12=octave up)")
    ap.add_argument("--f0-method", choices=["rmvpe", "fcpe", "crepe"], default="")
    ap.add_argument("--index-rate", type=float, default=-1.0)
    ap.add_argument("--protect", type=float, default=-1.0)
    ap.add_argument("--volume-envelope", type=float, default=-1.0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    applio_dir = cfg["engines"]["applio_dir"]
    ffmpeg = cfg["engines"]["ffmpeg"]
    outdir = args.outdir or cfg["paths"]["out_speech_dir"]

    if not applio_dir or not os.path.isdir(applio_dir):
        raise FileNotFoundError(f"Applio directory not found: {applio_dir}. Please configure engines.applio_dir in config.yaml.")

    sp_def = cfg["defaults"]["speech"]
    f0_method = args.f0_method or cfg["defaults"]["f0_method"]
    embedder = cfg["defaults"]["embedder_model"]
    index_rate = args.index_rate if args.index_rate >= 0 else sp_def["index_rate"]
    protect = args.protect if args.protect >= 0 else sp_def["protect"]
    volume_envelope = args.volume_envelope if args.volume_envelope >= 0 else sp_def["volume_envelope"]

    os.environ["APPLIO_LOGS_DIR"] = cfg["paths"]["logs_dir"]
    os.environ["APPLIO_ROOT"] = applio_dir
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.chdir(applio_dir)
    if applio_dir not in sys.path:
        sys.path.insert(0, applio_dir)

    import torch
    from rvc.infer.infer import VoiceConverter

    os.makedirs(outdir, exist_ok=True)
    stem = safe_name(args.stem_name or os.path.splitext(os.path.basename(args.input))[0])
    pth, idx = resolve_model(cfg["paths"]["models_dir"], args.model_pth, args.model_index)
    model_tag = safe_name(args.model_tag) if args.model_tag else safe_name(os.path.splitext(os.path.basename(pth))[0])
    out_wav = os.path.abspath(os.path.join(outdir, f"{stem}_{model_tag}.wav"))
    out_mp3 = os.path.abspath(os.path.join(outdir, f"{stem}_{model_tag}.mp3"))

    t0 = time.time()
    print(f"Converting speech '{args.input}' via {os.path.basename(pth)} (pitch={args.pitch}, f0={f0_method})...", flush=True)
    vc = VoiceConverter()
    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        if (total_b / (1024 ** 3)) <= 9.0 or (free_b / (1024 ** 3)) < 7.5:
            vc.config.x_pad, vc.config.x_query, vc.config.x_center, vc.config.x_max = (1, 4, 20, 22)

    vc.convert_audio(
        audio_input_path=args.input,
        audio_output_path=out_wav,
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

    res = subprocess.run([
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", out_wav,
        "-af", "highpass=f=70,loudnorm=I=-16:TP=-1.5:LRA=11",
        "-c:a", "libmp3lame", "-b:a", "256k",
        out_mp3,
    ], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg MP3 export failed: {res.stderr[-500:]}")

    elapsed = round(time.time() - t0, 1)
    payload = {
        "out_wav": out_wav,
        "out_mp3": out_mp3,
        "model_name": os.path.basename(pth),
        "pitch": args.pitch,
        "f0_method": f0_method,
        "elapsed_s": elapsed,
    }
    print(f"DONE in {elapsed:.1f}s!\n  WAV: {out_wav}\n  MP3: {out_mp3}", flush=True)
    print("RESULT_JSON:" + json.dumps(payload, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
