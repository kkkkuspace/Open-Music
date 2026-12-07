# -*- coding: utf-8 -*-
"""Stage A: Synthesize the 18-segment 4-register balanced speech corpus using
local Fun-CosyVoice3-0.5B with automatic CAM++ speaker similarity & tail QC.

Run inside your CosyVoice Python environment:
  <cosyvoice_python> scripts/01_synth_speech_corpus.py --out-dir ./work/speech_raw

Please ensure your reference voice is your own voice or explicitly authorized.
"""
import argparse
import contextlib
import json
import os
import random
import re
import sys
import time
import numpy as np
import soundfile as sf

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from studio.config_loader import load_config

SAMPLE_RATE = 24000
DEFAULT_PROMPT_FILE = os.path.join(REPO_ROOT, "prompts", "speech_corpus_18_zh.txt")


def load_prompt_segments(prompt_file: str) -> list:
    """Parse numbered `[01]` .. `[18]` segments from a UTF-8 prompt script file."""
    with open(prompt_file, "r", encoding="utf-8-sig") as f:
        lines = f.readlines()

    segments = []
    cur_id = None
    buf = []
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith("#"):
            continue
        m = re.fullmatch(r"\[(\d+)\]", s)
        if m:
            if cur_id is not None and buf:
                segments.append((cur_id, "".join(buf).strip()))
            cur_id = int(m.group(1))
            buf = []
        else:
            buf.append(s)
    if cur_id is not None and buf:
        segments.append((cur_id, "".join(buf).strip()))
    return segments


@contextlib.contextmanager
def qwen_full_precision_load():
    """Compatibility helper for Transformers 5 + CosyVoice3 Qwen2 weights."""
    import torch
    import transformers
    Qwen2ForCausalLM = getattr(transformers, "Qwen2ForCausalLM", None)
    if Qwen2ForCausalLM is None:
        yield
        return
    owned = Qwen2ForCausalLM.__dict__.get("from_pretrained")
    original = Qwen2ForCausalLM.from_pretrained

    def load(cls, *args, **kwargs):
        if "dtype" not in kwargs and "torch_dtype" not in kwargs:
            kwargs["torch_dtype"] = torch.float32
        return original(*args, **kwargs)

    Qwen2ForCausalLM.from_pretrained = classmethod(load)
    try:
        yield
    finally:
        if owned is None:
            del Qwen2ForCausalLM.from_pretrained
        else:
            Qwen2ForCausalLM.from_pretrained = owned


def repair_qwen_cache(model):
    """Fix KV-cache attention mask prefix length under Transformers 5."""
    import torch
    from cosyvoice.llm import llm as llm_module
    Qwen2Encoder = getattr(llm_module, "Qwen2Encoder", None)
    if Qwen2Encoder is None:
        return
    components = getattr(model, "model", model)
    encoder = getattr(getattr(components, "llm", None), "llm", None)
    if not isinstance(encoder, Qwen2Encoder):
        return
    original = encoder.forward_one_step

    def forward_one_step(xs, masks, cache=None):
        if cache is not None and masks.shape[-1] == xs.shape[1]:
            length = cache.get_seq_length() if hasattr(cache, "get_seq_length") else cache[0][0].shape[-2]
            if length:
                prefix = masks.new_ones((*masks.shape[:-1], length))
                masks = torch.cat((prefix, masks), dim=-1)
        return original(xs, masks, cache)

    encoder.forward_one_step = forward_one_step


def set_seed(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_spk_embedding(model, wav_path: str) -> np.ndarray:
    emb = model.frontend._extract_spk_embedding(wav_path)
    arr = emb.detach().cpu().numpy().reshape(-1)
    return arr / (np.linalg.norm(arr) + 1e-9)


def qc_audio(wav: np.ndarray, sr: int, text: str, spk_sim: float) -> dict:
    dur = len(wav) / sr
    n_chars = len([c for c in text if "\u4e00" <= c <= "\u9fff"])
    chars_per_sec = n_chars / max(dur, 0.1)
    rms_db = float(20 * np.log10(np.sqrt(np.mean(wav ** 2)) + 1e-9))
    peak_db = float(20 * np.log10(np.max(np.abs(wav)) + 1e-9))
    clipped = int(np.sum(np.abs(wav) >= 0.995))

    tail_80 = wav[-int(sr * 0.08):] if len(wav) > int(sr * 0.08) else wav
    tail_db = float(20 * np.log10(np.sqrt(np.mean(tail_80 ** 2)) + 1e-9))

    hop = int(sr * 0.02)
    frm_db = np.array([
        20 * np.log10(np.sqrt(np.mean(wav[i:i + hop] ** 2)) + 1e-9)
        for i in range(0, max(1, len(wav) - hop), hop)
    ])
    max_sil_s = 0.0
    cur = 0
    for v in frm_db:
        if v < -45.0:
            cur += 1
            if cur * 0.02 > max_sil_s:
                max_sil_s = cur * 0.02
        else:
            cur = 0

    issues = []
    if dur < 10.0 or dur > 36.0:
        issues.append(f"duration_out_of_range({dur:.2f}s)")
    if chars_per_sec < 2.2 or chars_per_sec > 6.5:
        issues.append(f"rate_abnormal({chars_per_sec:.2f}ch/s)")
    if tail_db > -20.0:
        issues.append(f"possible_tail_cutoff(tail={tail_db:.1f}dB)")
    if clipped > 20:
        issues.append(f"clipping({clipped})")
    if spk_sim < 0.72:
        issues.append(f"low_spk_sim({spk_sim:.3f})")
    if max_sil_s > 2.5:
        issues.append(f"long_silence_gap({max_sil_s:.2f}s)")

    return {
        "duration_s": round(dur, 2),
        "n_chars": n_chars,
        "chars_per_sec": round(chars_per_sec, 2),
        "rms_db": round(rms_db, 1),
        "peak_db": round(peak_db, 1),
        "tail_80ms_db": round(tail_db, 1),
        "max_sil_s": round(max_sil_s, 2),
        "clipped": clipped,
        "spk_sim_vs_ref": round(float(spk_sim), 4),
        "pass": len(issues) == 0,
        "issues": issues,
    }


def main():
    ap = argparse.ArgumentParser(description="Synthesize 18-segment balanced speech corpus via local CosyVoice3")
    ap.add_argument("--config", default="", help="Path to config.yaml")
    ap.add_argument("--prompts", default=DEFAULT_PROMPT_FILE, help="Prompt text file containing [01]..[18] blocks")
    ap.add_argument("--ref-audio", default="", help="Reference WAV path (defaults to config.yaml)")
    ap.add_argument("--ref-text", default="", help="Exact transcript of reference WAV (defaults to config.yaml)")
    ap.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "work", "speech_raw"), help="Output WAV directory")
    ap.add_argument("--only", default="", help="Comma-separated segment IDs, e.g. 1,2,3")
    ap.add_argument("--force", action="store_true", help="Overwrite segments that already passed QC")
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--max-retries", type=int, default=3)
    args = ap.parse_args()

    cfg = load_config(args.config)
    cosy_dir = cfg["engines"]["cosyvoice_dir"]
    model_dir = cfg["engines"]["cosyvoice_model_dir"]
    ref_audio = args.ref_audio or cfg["reference"]["audio"]
    ref_text = args.ref_text or cfg["reference"]["text"]

    if not cosy_dir or not os.path.isdir(cosy_dir):
        raise FileNotFoundError(f"CosyVoice checkout directory not found: {cosy_dir}. Please configure engines.cosyvoice_dir in config.yaml.")
    if not model_dir or not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Fun-CosyVoice3-0.5B model directory not found: {model_dir}.")
    if not os.path.isfile(ref_audio):
        raise FileNotFoundError(f"Reference audio WAV not found: {ref_audio}. Please set reference.audio in config.yaml.")
    if not ref_text:
        raise ValueError("Reference transcript is empty. Please set reference.text in config.yaml or --ref-text.")

    segments = load_prompt_segments(args.prompts)
    if not segments:
        raise RuntimeError(f"No [NN] text segments found in {args.prompts}")

    os.makedirs(args.out_dir, exist_ok=True)
    for p in (os.path.join(cosy_dir, "third_party", "Matcha-TTS"), cosy_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch
    import torchaudio
    from cosyvoice.cli.cosyvoice import AutoModel

    print(f"Loading CosyVoice3 from {model_dir} (CUDA={torch.cuda.is_available()})...", flush=True)
    t0 = time.time()
    with qwen_full_precision_load():
        model = AutoModel(model_dir=model_dir)
    repair_qwen_cache(model)
    print(f"Model loaded in {time.time() - t0:.1f}s (sample_rate={model.sample_rate})", flush=True)

    ref_emb = compute_spk_embedding(model, ref_audio)
    prompt_text = f"You are a helpful assistant.<|endofprompt|>{ref_text}"

    want_ids = None
    if args.only.strip():
        want_ids = set(int(x.strip()) for x in args.only.split(",") if x.strip())

    report_path = os.path.join(args.out_dir, "speech_qc_report.json")
    report = {}
    if os.path.exists(report_path):
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                report = json.load(f)
        except Exception:
            report = {}

    for seg_id, text in segments:
        if want_ids is not None and seg_id not in want_ids:
            continue
        key = f"speech_{seg_id:02d}"
        out_wav = os.path.join(args.out_dir, f"{key}.wav")
        if os.path.exists(out_wav) and not args.force and report.get(key, {}).get("pass"):
            print(f"[SKIP] {key} already passed QC.", flush=True)
            continue

        best_wav = None
        best_qc = None
        best_score = -1e9
        for attempt in range(args.max_retries):
            cur_seed = args.seed if attempt == 0 else (args.seed + seg_id * 100 + attempt)
            cur_text = text if attempt == 0 else (text + " ")
            set_seed(cur_seed)
            ts = time.time()
            chunks = list(model.inference_zero_shot(cur_text, prompt_text, ref_audio, stream=False))
            pieces = [c["tts_speech"] for c in chunks if c.get("tts_speech") is not None]
            wav_t = torch.cat([torch.as_tensor(p, dtype=torch.float32).reshape(-1) for p in pieces])
            sr = int(getattr(model, "sample_rate", SAMPLE_RATE) or SAMPLE_RATE)
            if sr != SAMPLE_RATE:
                wav_t = torchaudio.functional.resample(wav_t, sr, SAMPLE_RATE)
            wav_np = np.clip(wav_t.detach().cpu().numpy(), -1.0, 1.0)

            tmp_wav = os.path.join(args.out_dir, f".tmp_{key}.wav")
            sf.write(tmp_wav, wav_np, SAMPLE_RATE, subtype="PCM_16")
            emb = compute_spk_embedding(model, tmp_wav)
            try:
                os.remove(tmp_wav)
            except OSError:
                pass

            sim = float(np.dot(ref_emb, emb))
            qc = qc_audio(wav_np, SAMPLE_RATE, text, sim)
            qc["seed"] = cur_seed
            qc["attempt"] = attempt + 1
            qc["gen_time_s"] = round(time.time() - ts, 1)
            print(
                f"[{key} try {attempt+1}] dur={qc['duration_s']}s sim={qc['spk_sim_vs_ref']:.3f} "
                f"rate={qc['chars_per_sec']}ch/s tail={qc['tail_80ms_db']}dB pass={qc['pass']} {qc['issues']}",
                flush=True,
            )
            score = sim - 0.5 * len(qc["issues"])
            if score > best_score:
                best_score = score
                best_wav = wav_np
                best_qc = qc
            if qc["pass"]:
                break

        sf.write(out_wav, best_wav, SAMPLE_RATE, subtype="PCM_16")
        report[key] = best_qc
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    tot_dur = sum(v.get("duration_s", 0) for v in report.values())
    passed = sum(1 for v in report.values() if v.get("pass"))
    print(f"=== DONE: {len(report)} segments, {passed} passed QC, total={tot_dur:.1f}s ({tot_dur/60:.2f} min) ===", flush=True)


if __name__ == "__main__":
    main()
