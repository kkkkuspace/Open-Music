# -*- coding: utf-8 -*-
"""Stage C: Anti-breath-artifact RVC training dataset preparation & QC audit.

Combines your synthesized speech corpus (`--speech-dir`) and your SVC singing
corpus (`--sing-dir`) into one clean, loudness-balanced RVC dataset folder:
  - Resamples to uniform mono target rate (default 32000 Hz or 40000 Hz)
  - Applies gentle 75 Hz high-pass + -44 dB sub-floor gate (preserves natural
    unvoiced breaths so RVC does NOT learn chopped/metallic breath artifacts!)
  - Loudness-normalizes clips to a consistent RMS target with peak headroom guard
  - Writes a full JSON quality audit report (duration, RMS, peak, clipping)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import numpy as np
import soundfile as sf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from studio.config_loader import load_config

AUDIO_EXTS = (".wav", ".flac", ".mp3", ".m4a", ".ogg")


def safe_stem(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "_", name).strip("_") or "clip"


def collect_audio_files(folder: str) -> list:
    if not folder or not os.path.isdir(folder):
        return []
    found = []
    for root, _, files in os.walk(folder):
        for fn in sorted(files):
            if fn.lower().endswith(AUDIO_EXTS) and not fn.startswith("."):
                found.append(os.path.join(root, fn))
    return found


def preprocess_file(ffmpeg: str, src: str, dst: str, target_sr: int, target_rms_db: float):
    # Gentle 75Hz HPF + -44dB soft gate (preserves -40..-26dB soft breaths intact)
    af = "highpass=f=75,agate=threshold=0.0063:ratio=2.5:attack=15:release=250"
    res = subprocess.run([
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", src, "-ac", "1", "-ar", str(target_sr),
        "-af", af, "-c:a", "pcm_f32le", dst,
    ], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg failed on {src}:\n{res.stderr[-500:]}")

    wav, sr = sf.read(dst, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)

    # Measure active RMS (ignore near-silent regions < -45 dBFS)
    hop = max(1, int(sr * 0.02))
    active_sq = []
    for i in range(0, len(wav) - hop + 1, hop):
        seg = wav[i:i + hop]
        e = float(np.mean(seg ** 2))
        if 10.0 * np.log10(e + 1e-12) > -45.0:
            active_sq.append(e)
    active_rms = float(np.sqrt(np.mean(active_sq))) if active_sq else float(np.sqrt(np.mean(wav ** 2)) + 1e-9)
    cur_rms_db = float(20.0 * np.log10(active_rms + 1e-9))

    # Gentle RMS alignment capped at +/- 9 dB + -1.0 dBFS peak limiter guard
    gain_db = float(np.clip(target_rms_db - cur_rms_db, -9.0, 9.0))
    wav = wav * (10.0 ** (gain_db / 20.0))
    peak = float(np.max(np.abs(wav)) + 1e-9)
    if peak > 0.891:  # -1.0 dBFS
        wav = wav * (0.891 / peak)

    sf.write(dst, wav, sr, subtype="PCM_16")

    dur = len(wav) / sr
    final_rms = float(20.0 * np.log10(np.sqrt(np.mean(wav ** 2)) + 1e-9))
    final_peak = float(20.0 * np.log10(np.max(np.abs(wav)) + 1e-9))
    clipped = int(np.sum(np.abs(wav) >= 0.995))
    return {
        "duration_s": round(dur, 2),
        "rms_db": round(final_rms, 1),
        "peak_db": round(final_peak, 1),
        "clipped": clipped,
        "gain_applied_db": round(gain_db, 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Clean and combine speech + SVC singing audio into an RVC dataset")
    ap.add_argument("--config", default="", help="Path to config.yaml")
    ap.add_argument("--speech-dir", default="", help="Directory of synthesized speech WAVs")
    ap.add_argument("--sing-dir", default="", help="Directory of SVC singing WAVs")
    ap.add_argument("--out-dir", required=True, help="Output RVC dataset directory")
    ap.add_argument("--sr", type=int, default=32000, choices=[32000, 40000, 48000], help="Target sample rate")
    ap.add_argument("--target-rms-db", type=float, default=-18.5, help="Active-speech target RMS in dBFS")
    args = ap.parse_args()

    cfg = load_config(args.config)
    ffmpeg = cfg["engines"]["ffmpeg"]

    speech_files = collect_audio_files(args.speech_dir)
    sing_files = collect_audio_files(args.sing_dir)
    if not speech_files and not sing_files:
        ap.error("Provide at least one non-empty directory via --speech-dir and/or --sing-dir.")

    os.makedirs(args.out_dir, exist_ok=True)
    records = []
    speech_dur = 0.0
    sing_dur = 0.0

    for idx, src in enumerate(speech_files, 1):
        stem = safe_stem(os.path.splitext(os.path.basename(src))[0])
        out_name = f"speech_{idx:03d}_{stem}.wav"
        stats = preprocess_file(ffmpeg, src, os.path.join(args.out_dir, out_name), args.sr, args.target_rms_db)
        speech_dur += stats["duration_s"]
        records.append({"kind": "speech", "file": out_name, **stats})
        print(f"[speech {idx}/{len(speech_files)}] {out_name}: {stats['duration_s']}s rms={stats['rms_db']}dB peak={stats['peak_db']}dB", flush=True)

    for idx, src in enumerate(sing_files, 1):
        stem = safe_stem(os.path.splitext(os.path.basename(src))[0])
        out_name = f"sing_{idx:03d}_{stem}.wav"
        stats = preprocess_file(ffmpeg, src, os.path.join(args.out_dir, out_name), args.sr, args.target_rms_db)
        sing_dur += stats["duration_s"]
        records.append({"kind": "sing", "file": out_name, **stats})
        print(f"[sing   {idx}/{len(sing_files)}] {out_name}: {stats['duration_s']}s rms={stats['rms_db']}dB peak={stats['peak_db']}dB", flush=True)

    total_dur = speech_dur + sing_dur
    report = {
        "target_sr": args.sr,
        "target_rms_db": args.target_rms_db,
        "speech_count": len(speech_files),
        "speech_minutes": round(speech_dur / 60.0, 2),
        "sing_count": len(sing_files),
        "sing_minutes": round(sing_dur / 60.0, 2),
        "total_minutes": round(total_dur / 60.0, 2),
        "total_clipped_samples": sum(r["clipped"] for r in records),
        "files": records,
    }
    report_path = os.path.join(args.out_dir, "dataset_qc_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(
        f"\nDONE! Total={report['total_minutes']} min "
        f"(speech={report['speech_minutes']} min, sing={report['sing_minutes']} min). "
        f"Report: {report_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
