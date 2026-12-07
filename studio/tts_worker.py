# -*- coding: utf-8 -*-
"""One-shot local Fun-CosyVoice3-0.5B zero-shot TTS worker.
Invoked in your CosyVoice Python environment by studio/web_studio.py or CLI.

Outputs a 24 kHz PCM_16 WAV and prints a structured `RESULT_JSON:{...}` line
with duration, speaking rate, tail check, and CAM++ speaker similarity.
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
    """Fix attention mask prefix length when KV cache is active under Transformers 5."""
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


def split_text_chunks(text: str, max_chars: int = 135) -> list:
    """Split long or multi-paragraph text into clean sentence-terminated chunks."""
    raw_lines = [ln.strip() for ln in re.split(r"[\r\n]+", text.strip()) if ln.strip()]
    chunks = []
    for para in raw_lines:
        if len(para) <= max_chars:
            chunks.append(para)
            continue
        parts = re.split(r"(?<=[。！？!?；;])", para)
        buf = ""
        for p in parts:
            p = p.strip()
            if not p:
                continue
            if len(buf) + len(p) <= max_chars:
                buf += p
            else:
                if buf:
                    chunks.append(buf)
                if len(p) <= max_chars:
                    buf = p
                else:
                    subparts = re.split(r"(?<=[，,、])", p)
                    subbuf = ""
                    for sp in subparts:
                        if len(subbuf) + len(sp) <= max_chars:
                            subbuf += sp
                        else:
                            if subbuf:
                                chunks.append(subbuf)
                            subbuf = sp
                    buf = subbuf
        if buf:
            chunks.append(buf)

    end_puncts = set("。！？!?….;；")
    cleaned = []
    for c in chunks:
        c = c.strip()
        if not c:
            continue
        if c[-1] not in end_puncts:
            c = c + "。"
        cleaned.append(c)
    return cleaned


def main():
    ap = argparse.ArgumentParser(description="Local Fun-CosyVoice3-0.5B zero-shot TTS worker")
    ap.add_argument("--config", default="", help="Path to config.yaml")
    ap.add_argument("--text", default="", help="Text to synthesize")
    ap.add_argument("--text-file", default="", help="UTF-8 text file to synthesize (recommended on Windows)")
    ap.add_argument("--out", required=True, help="Output WAV path")
    ap.add_argument("--ref-audio", default="", help="Reference WAV path (defaults to config.yaml)")
    ap.add_argument("--ref-text", default="", help="Exact transcript of reference WAV")
    ap.add_argument("--ref-text-file", default="", help="UTF-8 file containing reference transcript")
    ap.add_argument("--seed", type=int, default=-1, help="-1 for random seed")
    ap.add_argument("--speed", type=float, default=1.0, help="Speech speed factor (0.75..1.35)")
    ap.add_argument("--pause-ms", type=int, default=180, help="Pause between chunks in ms")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cosy_dir = cfg["engines"]["cosyvoice_dir"]
    model_dir = cfg["engines"]["cosyvoice_model_dir"]

    if not cosy_dir or not os.path.isdir(cosy_dir):
        raise FileNotFoundError(f"CosyVoice directory not found: {cosy_dir}. Please configure engines.cosyvoice_dir in config.yaml.")
    if not model_dir or not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Fun-CosyVoice3-0.5B model directory not found: {model_dir}.")

    text = args.text
    if args.text_file and os.path.isfile(args.text_file):
        with open(args.text_file, "r", encoding="utf-8-sig") as f:
            text = f.read()
    text = (text or "").strip()
    if not text:
        raise ValueError("Empty input text.")

    ref_text = args.ref_text
    if args.ref_text_file and os.path.isfile(args.ref_text_file):
        with open(args.ref_text_file, "r", encoding="utf-8-sig") as f:
            ref_text = f.read().strip()
    ref_text = ref_text or cfg["reference"]["text"]

    ref_audio = args.ref_audio or cfg["reference"]["audio"]
    if not os.path.isfile(ref_audio):
        raise FileNotFoundError(f"Reference audio not found: {ref_audio}")
    if not ref_text:
        raise ValueError("Reference transcript is empty. Set reference.text in config.yaml or pass --ref-text.")

    speed = float(np.clip(args.speed, 0.75, 1.35))
    seed = int(args.seed) if args.seed >= 0 else random.randint(10000, 99999999)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    for p in (os.path.join(cosy_dir, "third_party", "Matcha-TTS"), cosy_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch
    import torchaudio
    from cosyvoice.cli.cosyvoice import AutoModel

    t0 = time.time()
    print(f"[1/3] Loading local Fun-CosyVoice3-0.5B (CUDA={torch.cuda.is_available()})...", flush=True)
    with qwen_full_precision_load():
        model = AutoModel(model_dir=model_dir)
    repair_qwen_cache(model)
    load_s = time.time() - t0
    print(f"      Model ready in {load_s:.1f}s (sr={model.sample_rate})", flush=True)

    ref_emb = compute_spk_embedding(model, ref_audio)
    prompt_text = f"You are a helpful assistant.<|endofprompt|>{ref_text}"
    chunks = split_text_chunks(text)
    print(f"[2/3] Synthesizing {len(chunks)} chunk(s) (seed={seed}, speed={speed:.2f}x)...", flush=True)

    sr_model = int(getattr(model, "sample_rate", SAMPLE_RATE) or SAMPLE_RATE)
    pause_samples = np.zeros(int(SAMPLE_RATE * max(0, args.pause_ms) / 1000.0), dtype=np.float32)
    wav_parts = []
    t_gen = time.time()

    for idx, ch_text in enumerate(chunks):
        set_seed(seed + idx)
        print(f"      Chunk {idx + 1}/{len(chunks)}: {ch_text[:40]}{'...' if len(ch_text) > 40 else ''}", flush=True)
        out_gen = list(model.inference_zero_shot(
            ch_text,
            prompt_text,
            ref_audio,
            stream=False,
            speed=speed,
        ))
        pieces = [c["tts_speech"] for c in out_gen if c.get("tts_speech") is not None]
        if not pieces:
            continue
        wav_t = torch.cat([torch.as_tensor(p, dtype=torch.float32).reshape(-1) for p in pieces])
        if sr_model != SAMPLE_RATE:
            wav_t = torchaudio.functional.resample(wav_t, sr_model, SAMPLE_RATE)
        wav_np = np.clip(wav_t.detach().cpu().numpy(), -1.0, 1.0).astype(np.float32)
        wav_parts.append(wav_np)
        if idx < len(chunks) - 1 and len(pause_samples) > 0:
            wav_parts.append(pause_samples)

    if not wav_parts:
        raise RuntimeError("CosyVoice3 returned no audio chunks.")

    full_wav = np.concatenate(wav_parts, axis=0)
    pk = float(np.max(np.abs(full_wav)) + 1e-9)
    if pk > 0.944:
        full_wav = full_wav * (0.944 / pk)

    sf.write(args.out, full_wav, SAMPLE_RATE, subtype="PCM_16")
    gen_s = time.time() - t_gen

    print("[3/3] Computing CAM++ speaker similarity and audio QC...", flush=True)
    emb = compute_spk_embedding(model, args.out)
    spk_sim = float(np.dot(ref_emb, emb))

    dur = len(full_wav) / SAMPLE_RATE
    n_zh = len([c for c in text if "\u4e00" <= c <= "\u9fff"])
    n_eff = n_zh if n_zh > 0 else len(re.sub(r"\s+", "", text))
    rate = n_eff / max(dur, 0.1)
    rms_db = float(20.0 * np.log10(np.sqrt(np.mean(full_wav ** 2)) + 1e-9))
    peak_db = float(20.0 * np.log10(np.max(np.abs(full_wav)) + 1e-9))
    tail_80 = full_wav[-int(SAMPLE_RATE * 0.08):] if len(full_wav) > int(SAMPLE_RATE * 0.08) else full_wav
    tail_db = float(20.0 * np.log10(np.sqrt(np.mean(tail_80 ** 2)) + 1e-9))
    clipped = int(np.sum(np.abs(full_wav) >= 0.995))

    result = {
        "out_wav": os.path.abspath(args.out),
        "sample_rate": SAMPLE_RATE,
        "duration_s": round(dur, 2),
        "n_chars": n_eff,
        "chars_per_sec": round(rate, 2),
        "rms_db": round(rms_db, 1),
        "peak_db": round(peak_db, 1),
        "tail_80ms_db": round(tail_db, 1),
        "clipped": clipped,
        "spk_sim": round(spk_sim, 4),
        "seed": seed,
        "speed": round(speed, 2),
        "chunks": len(chunks),
        "load_time_s": round(load_s, 1),
        "gen_time_s": round(gen_s, 1),
        "total_time_s": round(time.time() - t0, 1),
    }
    print("RESULT_JSON:" + json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
