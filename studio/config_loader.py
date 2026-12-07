# -*- coding: utf-8 -*-
"""Unified configuration loader for Open-Music.

Resolution order:
  1. Explicit `config_path` argument (if provided)
  2. `OPEN_MUSIC_CONFIG` environment variable
  3. `<repo_root>/config.local.yaml`
  4. `<repo_root>/config.yaml`
  5. `<repo_root>/config.example.yaml` (fallback template)

Relative paths under `paths.*` and `reference.audio` resolve relative to
the repository root so users can clone the repo anywhere without editing code.
"""
import os
import re
from typing import Any, Dict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _simple_yaml_parse(text: str) -> Dict[str, Any]:
    """Minimal fallback parser for simple nested YAML when PyYAML is unavailable."""
    root: Dict[str, Any] = {}
    stack = [(-1, root)]
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        # Remove inline comments outside quotes
        in_quote = False
        qchar = ""
        clean_chars = []
        for ch in raw:
            if ch in ("'", '"') and (not in_quote or ch == qchar):
                in_quote = not in_quote
                qchar = ch if in_quote else ""
            elif ch == "#" and not in_quote:
                break
            clean_chars.append(ch)
        line = "".join(clean_chars).rstrip()
        if not line.strip() or ":" not in line:
            continue
        indent = len(line) - len(line.lstrip(" "))
        key, val = line.strip().split(":", 1)
        key = key.strip()
        val = val.strip()

        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]

        if val == "":
            node: Dict[str, Any] = {}
            parent[key] = node
            stack.append((indent, node))
        else:
            if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                parsed: Any = val[1:-1]
            elif val.lower() in ("true", "false"):
                parsed = val.lower() == "true"
            elif re.fullmatch(r"-?\d+", val):
                parsed = int(val)
            elif re.fullmatch(r"-?\d+\.\d+", val):
                parsed = float(val)
            else:
                parsed = val
            parent[key] = parsed
    return root


def _load_yaml_file(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8-sig") as f:
        text = f.read()
    try:
        import yaml  # type: ignore
        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except ImportError:
        return _simple_yaml_parse(text)


def resolve_repo_path(val: str) -> str:
    if not val:
        return ""
    val = os.path.expanduser(str(val).strip())
    if os.path.isabs(val):
        return os.path.normpath(val)
    return os.path.normpath(os.path.join(REPO_ROOT, val))


def find_config_file(explicit_path: str = "") -> str:
    candidates = [
        explicit_path,
        os.environ.get("OPEN_MUSIC_CONFIG", ""),
        os.path.join(REPO_ROOT, "config.local.yaml"),
        os.path.join(REPO_ROOT, "config.yaml"),
        os.path.join(REPO_ROOT, "config.example.yaml"),
    ]
    for p in candidates:
        if p and os.path.isfile(p):
            return os.path.abspath(p)
    raise FileNotFoundError(
        f"No config file found in {REPO_ROOT}. Copy config.example.yaml to config.yaml and configure your local paths."
    )


def load_config(explicit_path: str = "") -> Dict[str, Any]:
    cfg_path = find_config_file(explicit_path)
    raw = _load_yaml_file(cfg_path)

    engines = raw.get("engines") or {}
    paths = raw.get("paths") or {}
    reference = raw.get("reference") or {}
    defaults = raw.get("defaults") or {}
    singing_def = defaults.get("singing") or {}
    speech_def = defaults.get("speech") or {}
    server = raw.get("server") or {}

    applio_dir = os.path.normpath(str(engines.get("applio_dir") or ""))
    applio_py = os.path.normpath(str(engines.get("applio_python") or ""))
    ffmpeg_bin = str(engines.get("ffmpeg") or "").strip()
    if ffmpeg_bin:
        ffmpeg_bin = os.path.normpath(ffmpeg_bin)
    elif applio_dir:
        ffmpeg_bin = os.path.join(applio_dir, "ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    else:
        ffmpeg_bin = "ffmpeg"

    demucs_py = str(engines.get("demucs_python") or "").strip()
    demucs_py = os.path.normpath(demucs_py) if demucs_py else applio_py
    sep_py = str(engines.get("separator_python") or "").strip()
    sep_py = os.path.normpath(sep_py) if sep_py else demucs_py

    cosy_dir = str(engines.get("cosyvoice_dir") or "").strip()
    cosy_py = str(engines.get("cosyvoice_python") or "").strip()
    cosy_model = str(engines.get("cosyvoice_model_dir") or "").strip()
    if cosy_dir and not cosy_model:
        cosy_model = os.path.join(cosy_dir, "pretrained_models", "Fun-CosyVoice3-0.5B")

    return {
        "config_file": cfg_path,
        "repo_root": REPO_ROOT,
        "engines": {
            "applio_dir": applio_dir,
            "applio_python": applio_py,
            "ffmpeg": ffmpeg_bin,
            "separator_python": sep_py,
            "demucs_python": demucs_py,
            "demucs_model": str(engines.get("demucs_model") or "htdemucs"),
            "cosyvoice_dir": os.path.normpath(cosy_dir) if cosy_dir else "",
            "cosyvoice_python": os.path.normpath(cosy_py) if cosy_py else "",
            "cosyvoice_model_dir": os.path.normpath(cosy_model) if cosy_model else "",
        },
        "paths": {
            "models_dir": resolve_repo_path(paths.get("models_dir") or "./models"),
            "out_songs_dir": resolve_repo_path(paths.get("out_songs_dir") or "./outputs/songs"),
            "out_speech_dir": resolve_repo_path(paths.get("out_speech_dir") or "./outputs/speech"),
            "out_tts_dir": resolve_repo_path(paths.get("out_tts_dir") or "./outputs/tts"),
            "cache_stems_dir": resolve_repo_path(paths.get("cache_stems_dir") or "./_cache_stems"),
            "sep_models_dir": resolve_repo_path(paths.get("sep_models_dir") or "./_sep_models"),
            "album_mix_dir": resolve_repo_path(paths.get("album_mix_dir") or paths.get("album_dry_dir") or "./outputs/album/mix"),
            "album_acappella_dir": resolve_repo_path(paths.get("album_acappella_dir") or "./outputs/album/acappella"),
            "logs_dir": resolve_repo_path(paths.get("logs_dir") or "./logs"),
        },
        "reference": {
            "audio": resolve_repo_path(reference.get("audio") or "./reference/sample_ref.wav"),
            "text": str(reference.get("text") or "").strip(),
        },
        "defaults": {
            "f0_method": str(defaults.get("f0_method") or "rmvpe"),
            "embedder_model": str(defaults.get("embedder_model") or "contentvec"),
            "singing": {
                "sep_mode": str(singing_def.get("sep_mode") or "roformer3"),
                "backing_mode": str(singing_def.get("backing_mode") or "keep"),
                "backing_db": float(singing_def.get("backing_db", -4.0)),
                "volume_envelope": float(singing_def.get("volume_envelope", 0.25)),
                "protect": float(singing_def.get("protect", 0.33)),
                "index_rate": float(singing_def.get("index_rate", 0.40)),
            },
            "speech": {
                "volume_envelope": float(speech_def.get("volume_envelope", 0.30)),
                "protect": float(speech_def.get("protect", 0.33)),
                "index_rate": float(speech_def.get("index_rate", 0.45)),
            },
        },
        "server": {
            "host": str(server.get("host") or "127.0.0.1"),
            "port": int(server.get("port", 7865)),
        },
    }
