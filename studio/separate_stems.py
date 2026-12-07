# -*- coding: utf-8 -*-
"""Modular 2-stem / 3-stem vocal separation worker for Open-Music.

Runs in your separation Python environment (`engines.separator_python` in config.yaml):
  - demucs    : htdemucs 2-stem (vocals + instrumental)
  - roformer2 : BS-RoFormer ep317 2-stem (all_vocals + instrumental)
  - roformer3 : 3-stem cascade:
      Stage 1 : BS-RoFormer ep317 -> all_vocals + pure instrumental
      Stage 2 : Mel-Band RoFormer Karaoke (aufr33_viperx) on all_vocals -> lead_vocals + backing_vocals
  - --dereverb: Optional Stage 2.5 Mel-Band RoFormer De-Reverb (less_aggressive) on lead_vocals
                to strip baked-in reverb before RVC while preserving soft singing breaths.

Frees CUDA VRAM between stages so peak memory stays safe on 8 GB GPUs.
"""
import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from studio.config_loader import load_config

BS_ROFORMER_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
DEREVERB_MODEL = "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt"


def free_cuda():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def run_audio_separator_stage(input_wav: str, out_dir: str, model_dir: str, model_filename: str, stage_label: str) -> list:
    from audio_separator.separator import Separator
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    print(f"      [{stage_label}] Loading {model_filename}...", flush=True)
    sep = Separator(
        model_file_dir=model_dir,
        output_dir=out_dir,
        output_format="WAV",
        sample_rate=44100,
        use_autocast=True,
    )
    sep.load_model(model_filename=model_filename)
    raw_outs = sep.separate(input_wav)
    abs_outs = [p if os.path.isabs(p) else os.path.join(out_dir, p) for p in raw_outs]
    del sep
    free_cuda()
    return abs_outs


def pick_stem(paths: list, include_tokens: tuple, exclude_tokens: tuple = ()) -> str:
    for p in paths:
        low = os.path.basename(p).lower()
        if any(t in low for t in include_tokens) and not any(e in low for e in exclude_tokens):
            return p
    raise RuntimeError(f"Could not match stem {include_tokens} from outputs: {[os.path.basename(x) for x in paths]}")


def main():
    ap = argparse.ArgumentParser(description="2-stem / 3-stem audio separation worker (Demucs / BS-RoFormer + Karaoke)")
    ap.add_argument("--config", default="", help="Path to config.yaml")
    ap.add_argument("--input", required=True, help="Pre-conditioned 44.1 kHz stereo WAV path")
    ap.add_argument("--outdir", required=True, help="Working directory for separated stems")
    ap.add_argument("--mode", choices=["demucs", "roformer2", "roformer3"], default="roformer3")
    ap.add_argument("--dereverb", action="store_true", help="Strip baked-in reverb from lead vocals before RVC")
    ap.add_argument("--model-dir", default="", help="Directory to store audio-separator weights")
    args = ap.parse_args()

    cfg = load_config(args.config)
    model_dir = args.model_dir or cfg["paths"]["sep_models_dir"]
    demucs_model = cfg["engines"]["demucs_model"]

    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()

    lead_dst = os.path.abspath(os.path.join(args.outdir, "lead_vocals.wav"))
    backing_dst = os.path.abspath(os.path.join(args.outdir, "backing_vocals.wav"))
    inst_dst = os.path.abspath(os.path.join(args.outdir, "no_vocals.wav"))
    has_backing = False

    if args.mode == "demucs":
        print(f"[1/4] Separating vocals & backing via local Demucs ({demucs_model}, 2-stem)...", flush=True)
        demucs_out = os.path.join(args.outdir, "demucs_out")
        os.makedirs(demucs_out, exist_ok=True)
        env = dict(os.environ)
        env.setdefault("TORCH_HOME", os.path.join(os.path.expanduser("~"), ".cache", "torch"))
        res = subprocess.run(
            [sys.executable, "-m", "demucs", "--two-stems=vocals", "-n", demucs_model, "-o", demucs_out, args.input],
            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if res.returncode != 0:
            raise RuntimeError(f"Demucs failed ({res.returncode}):\n{res.stderr[-800:]}")
        stem_base = os.path.splitext(os.path.basename(args.input))[0]
        stem_dir = os.path.join(demucs_out, demucs_model, stem_base)
        shutil.copy2(os.path.join(stem_dir, "vocals.wav"), lead_dst)
        shutil.copy2(os.path.join(stem_dir, "no_vocals.wav"), inst_dst)
    else:
        print(f"[1/4] Running Stage 1 vocal/instrumental separation via {BS_ROFORMER_MODEL}...", flush=True)
        s1_dir = os.path.join(args.outdir, "s1_bs_roformer")
        s1_outs = run_audio_separator_stage(args.input, s1_dir, model_dir, BS_ROFORMER_MODEL, "Stage 1/BS-RoFormer")
        all_vocals = pick_stem(s1_outs, ("(vocals)",), ("instrumental",))
        pure_inst = pick_stem(s1_outs, ("(instrumental)",))
        shutil.copy2(pure_inst, inst_dst)

        if args.mode == "roformer2":
            shutil.copy2(all_vocals, lead_dst)
        else:
            print(f"[1/4] Running Stage 2 lead/backing vocal split via {KARAOKE_MODEL}...", flush=True)
            s2_dir = os.path.join(args.outdir, "s2_karaoke")
            s2_outs = run_audio_separator_stage(all_vocals, s2_dir, model_dir, KARAOKE_MODEL, "Stage 2/Karaoke")
            # In Karaoke models: "(Vocals)" = Lead Vocals, "(Instrumental)" = Backing Vocals / Harmonies
            lead_raw = pick_stem(s2_outs, ("(vocals)",), ("instrumental",))
            backing_raw = pick_stem(s2_outs, ("(instrumental)",))
            shutil.copy2(lead_raw, lead_dst)
            shutil.copy2(backing_raw, backing_dst)
            has_backing = True

    if args.dereverb:
        print(f"[1/4] Running Stage 2.5 gentle De-Reverb on lead vocals via {DEREVERB_MODEL}...", flush=True)
        s3_dir = os.path.join(args.outdir, "s3_dereverb")
        s3_outs = run_audio_separator_stage(lead_dst, s3_dir, model_dir, DEREVERB_MODEL, "Stage 2.5/De-Reverb")
        dry_lead = pick_stem(s3_outs, ("noreverb", "dry"), ("(reverb)",))
        shutil.copy2(dry_lead, lead_dst)

    payload = {
        "mode": args.mode,
        "dereverb": bool(args.dereverb),
        "lead_wav": lead_dst,
        "backing_wav": backing_dst if has_backing else "",
        "inst_wav": inst_dst,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"Separation complete in {payload['elapsed_s']}s (mode={args.mode}, dereverb={args.dereverb}, has_backing={has_backing})", flush=True)
    print("RESULT_JSON:" + json.dumps(payload, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
