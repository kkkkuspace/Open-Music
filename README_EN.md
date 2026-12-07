# Open-Music · Few-Shot RVC Singing Pipeline & Local 3-Stem Cover Studio

**English** | [简体中文](README.md)

> Turn a **single ~10-second clean reference recording** into a natural, breath-artifact-free RVC singing & speech model using **zero-shot TTS multi-register speech expansion + SVC 6-song singing corpus expansion + gentle breath-preserving preprocessing**, paired with a **double-click local Gradio Web Studio** featuring **BS-RoFormer + Karaoke 3-stem vocal layering (Lead + Backing Vocals + Instrumental)**, **clean 1-MP3-per-song output**, and **one-click process-cache cleanup**.

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#prerequisites)
[![Local Offline](https://img.shields.io/badge/Runtime-100%25%20Local%20Offline-orange.svg)](#quick-start)

---

## Web Studio Preview

### 1. One-Click Cover (3-Stem Vocal Layering + Fast CPU Remix + One-Click Cache Cleanup)
![One-Click Singing Cover Studio](assets/studio_cover.png)

### 2. Speech Voice Conversion (File Upload + Live Microphone)
![Speech Voice Conversion](assets/studio_speech.png)

### 3. Zero-Shot Text-to-Speech (Fun-CosyVoice3-0.5B + CAM++ QC)
![Zero-Shot Text-to-Speech](assets/studio_tts.png)

---

## Key Features

1. **3-Stem Vocal Layering (Solves Chorus Harmony Clashing, Double-Voice Mud & Pitch Jumps)**
   - [studio/separate_stems.py](studio/separate_stems.py) cascades **BS-RoFormer ep317** (Vocals vs. Pure Instrumental) with **Mel-Band RoFormer Karaoke** (Lead Vocal vs. Backing Vocals / Harmonies), feeding ONLY the isolated lead melody into monophonic RVC.
   - **3 Backing Vocal Strategies** — switchable in seconds on CPU via **⚡ Fast Remix** without re-running separation or RVC:
     - **Plan A (Recommended)**: Keep separated original harmonies tucked softly behind the lead (`-4 dB` default + `140 Hz` HPF & gentle `3 kHz` pocket) for rich, album-like choruses;
     - **Plan B (Pure Solo)**: Completely remove backing vocals — strictly `RVC Lead + Pure Instrumental`;
     - **Plan C (Unified RVC Harmonies)**: Convert the backing vocal track through RVC as well (`protect=0.45`) and blend softly behind the lead.
   - Optional **✨ Lead De-Reverb** (`dereverb_mel_band_roformer_less_aggressive`) strips baked-in studio/live reverb before RVC; also supports fast 2-stem `htdemucs` and 2-stem `BS-RoFormer`.
2. **Few-Shot RVC Singing Model Methodology (~10s Reference → Balanced Singing & Speech Corpus)**
   - **Speech Corpus Expansion**: Includes a balanced [18-paragraph, 4-register Chinese prompt script](prompts/speech_corpus_18_zh.txt) and an automated CosyVoice3 batch synthesizer with CAM++ speaker-similarity & tail-cutoff QC ([scripts/01_synth_speech_corpus.py](scripts/01_synth_speech_corpus.py)), yielding ~7 minutes of crisp everyday timbre, bright upper-register vowels, and full sustained finals.
   - **Singing Corpus Expansion**: Use the exact same reference clip with a zero-shot SVC tool (such as Seed-VC) to cover 5–6 diverse songs (~18 minutes of melody, vibrato, and chest/head transitions), then clean and combine with the speech corpus.
3. **Systematically Eliminates Metallic Singing Breath Artifacts**
   - **Gentle Dataset Conditioning** ([scripts/02_prepare_dataset.py](scripts/02_prepare_dataset.py)): `75 Hz` high-pass filter + ultra-gentle `-44 dB` sub-floor gate (`agate=threshold=0.0063:ratio=2.5`) removes silent bleed while keeping natural `-40 to -26 dB` unvoiced breaths intact.
   - **Anti-Breath-Artifact Inference Defaults**: `RMVPE` + `volume_envelope=0.25` + `protect=0.33` + `index_rate=0.40`.
4. **Strict Single-File Output + Isolated Process Cache with One-Click Delete**
   - Every song exports **strictly ONE clean finished file (`outputs/songs/<song>.mp3`)** — no clutter of acappella/intermediate WAVs in your finished music folder.
   - All intermediate stems (`*_vc.wav`, `*_no_vocals.wav`, `*_backing_vocals.wav`) are isolated inside `_cache_stems/` for fast CPU remixing, with a prominent **🗑️ Delete All Process Files (`_cache_stems`)** button right in Tab 1 that frees disk space without ever touching finished MP3s.
5. **Double-Click Local Gradio Web Studio (Reuses Applio's Gradio, 8 GB VRAM Friendly)**
   - Four tabs: **🎤 One-Click Cover**, **🗣️ Speech VC (with Mic)**, **✍️ Zero-Shot TTS (CosyVoice3 + CAM++)**, and **📚 Local Library**.
   - Every GPU stage runs inside an isolated subprocess with explicit CUDA cache cleanup between separation stages — **0 MB idle VRAM** in the web UI. Automatically applies a **22-second low-VRAM sliding window** on ≤8 GB GPUs with **14-second CUDA OOM auto-retry**.
6. **Lossless ID3v2.3 Album Tagger & Square Cover Embedder**
   - [scripts/tag_album_id3.py](scripts/tag_album_id3.py) embeds full UTF-16 ID3v2.3 tags and 800×800 front cover art via FFmpeg `-c:a copy` (zero re-encoding) and verifies bit-identical audio stream MD5 on every track.

---

## End-to-End Workflow

```mermaid
flowchart TD
    A["~10s Clean Reference Audio<br/>(Your own or explicitly authorized voice)"] --> B["TTS 4-Register Speech Corpus<br/>18 Segments / ~7 min (CosyVoice3 / VoiceStudio)"]
    A --> C["Zero-Shot SVC Singing Corpus<br/>5–6 Songs / ~18 min (Seed-VC, etc.)"]
    B --> D["Gentle Breath-Preserving Cleaning & QC<br/>scripts/02_prepare_dataset.py"]
    C --> D
    D --> E["Train RVC in Applio<br/>RefineGAN 32kHz (Primary) / HiFi-GAN 40kHz (Universal)"]
    E --> F["Place .pth & .index in models/"]
    F --> G["studio/launch_web_studio.bat<br/>3-Stem Cover / Speech VC / Zero-Shot TTS"]
    G --> H["outputs/songs/&lt;song&gt;.mp3 (Single Final File)<br/>Intermediate stems isolated in _cache_stems/ (1-click delete)"]
```

For full training recipes, anti-breath-artifact analysis, and 3-stem notes, see **[docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)** (Chinese).

---

## Repository Structure

```text
open_music/
├── README.md                         # Chinese README
├── README_EN.md                      # English README
├── LICENSE                           # MIT License
├── .gitignore                        # Strict privacy & copyright shield (blocks audio/video/weights/caches/local config)
├── .gitattributes                    # Enforces LF for code/docs and CRLF for Windows .bat launchers
├── config.example.yaml               # Configuration template (copy to config.yaml locally)
├── assets/                           # Clean demo Web Studio screenshots (no personal data)
│   ├── studio_cover.png
│   ├── studio_speech.png
│   └── studio_tts.png
├── docs/
│   ├── TRAINING_GUIDE.md             # Full training methodology, anti-breath-artifact & 3-stem guide
│   └── COMPLIANCE.md                 # Voice rights, music copyright, AI labeling & third-party licenses
├── prompts/
│   └── speech_corpus_18_zh.txt       # 18-paragraph 4-register balanced Chinese speech corpus template
├── scripts/
│   ├── 01_synth_speech_corpus.py     # Batch CosyVoice3 speech corpus generator + CAM++ QC
│   ├── 02_prepare_dataset.py         # Speech + singing corpus cleaner & QC audit
│   └── tag_album_id3.py              # Lossless FFmpeg ID3v2.3 album tagger & cover embedder
└── studio/
    ├── config_loader.py              # Unified YAML/env config loader
    ├── separate_stems.py             # 3-stem / 2-stem vocal separation worker (BS-RoFormer + Karaoke + De-Reverb / Demucs)
    ├── sing_song.py                  # One-click singing cover (single MP3 output) & fast CPU remix engine
    ├── convert_speech.py             # Speech voice conversion engine
    ├── tts_worker.py                 # Isolated Fun-CosyVoice3-0.5B subprocess worker
    ├── web_studio.py                 # Local Gradio 4/5/6 four-tab visual console
    ├── launch_web_studio.bat         # Windows double-click Web Studio launcher
    ├── drag_cover_song.bat           # Windows drag-and-drop singing cover launcher
    └── drag_convert_speech.bat       # Windows drag-and-drop speech VC launcher
```

---

## Prerequisites

This repository contains **lightweight glue code, audio mixing, and documentation only** — no third-party binaries or model weights are bundled. Install the following local open-source tools separately:

1. **[Applio](https://github.com/IAHispano/Applio)** *(required)* — provides RVC training/inference, Gradio, SciPy, SoundFile, and `ffmpeg`.
2. **[python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator)** *(recommended for 3-stem layering)* and/or **[Demucs](https://github.com/facebookresearch/demucs)** *(fast 2-stem)* — install `pip install "audio-separator[gpu]"` and/or `pip install demucs`; weights download automatically into `_sep_models/` on first run.
3. **[Fun-CosyVoice3-0.5B](https://github.com/FunAudioLLM/CosyVoice)** *(optional)* — only needed for Tab 3 zero-shot TTS and automated Stage A speech corpus synthesis.

---

## Quick Start

### 1. Create Your Local Config
Copy `config.example.yaml` to `config.yaml` (ignored by `.gitignore` so your local paths are never committed) and fill in your local engine paths:

```yaml
engines:
  applio_dir: "D:/your/path/to/Applio"
  applio_python: "D:/your/path/to/Applio/env/python.exe"
  ffmpeg: "D:/your/path/to/Applio/ffmpeg.exe"
  separator_python: "D:/your/path/to/sep_venv/Scripts/python.exe"
  demucs_python: "D:/your/path/to/sep_venv/Scripts/python.exe"
  # Optional: only needed for Tab 3 TTS or batch speech corpus synthesis
  cosyvoice_dir: "D:/your/path/to/CosyVoice"
  cosyvoice_python: "D:/your/path/to/CosyVoice/.venv/Scripts/python.exe"
  cosyvoice_model_dir: "D:/your/path/to/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B"
```

### 2. Add Your Trained RVC Models
Place your `.pth` weights and `.index` files inside `models/` (subfolders are scanned recursively; filenames containing `recommended` are automatically prioritized).

### 3. Launch the Visual Web Studio
- **Windows (double-click)**: Double-click `studio/launch_web_studio.bat` — it automatically opens `http://127.0.0.1:7865` in your default browser.
- **CLI (Windows / Linux / macOS)**:
  ```bash
  /path/to/applio/python studio/web_studio.py --inbrowser
  ```

### 4. CLI & Drag-and-Drop Usage

```powershell
# 1) 3-stem one-click cover (Plan A: soft original harmonies -4 dB; exports strictly 1 file outputs/songs/my_song.mp3)
python studio/sing_song.py "path/to/my_song.mp3" --sep-mode roformer3 --backing-mode keep --backing-db -4.0 --keep-stems

# 2) Fast CPU remix to switch to Plan B (pure solo, zero backing vocals — updates outputs/songs/my_song.mp3 in place)
python studio/sing_song.py --remix-only --vc-wav "_cache_stems/my_song_vc.wav" --inst "_cache_stems/my_song_no_vocals.wav" --backing-mode remove --stem-name my_song

# 3) Speech voice conversion (adjust --pitch e.g. +10 or +12 for cross-gender conversion)
python studio/convert_speech.py "path/to/my_voice.wav" --pitch 0

# 4) Losslessly tag an MP3 album folder with ID3v2.3 + 800x800 cover art
python scripts/tag_album_id3.py --mp3-dir "outputs/album/mix" --artist "My Voice" --album "Cover Collection" --cover "my_cover.jpg"
```

---

## Compliance, Voice Rights & Copyright (Important)

Before using this project, please read **[docs/COMPLIANCE.md](docs/COMPLIANCE.md)**:

- **Voice Rights & Privacy**: Only train or synthesize voices that belong to **you** or for which you have **explicit authorization**. Impersonation, fraud, defamation, or unauthorized cloning of any individual is strictly prohibited.
- **Music Copyright**: Training stems and covers are strictly for personal study and research. Do not publicly distribute or monetize copyrighted songs without permission from the rights holders.
- **AI Content Disclosure**: When publishing AI-generated speech or vocal covers publicly, clearly label them as AI-generated in accordance with applicable laws and platform policies.
- **No Private Assets Bundled**: This repository contains zero personal voice recordings, model weights, or copyrighted audio.

---

## Credits

This project orchestrates the following open-source tools via external CLI/subprocess invocation (each governed by its own license):

- [Applio](https://github.com/IAHispano/Applio) / RVC (MIT License)
- [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) (`BS-RoFormer` / `Mel-Band RoFormer Karaoke`) (MIT License)
- [Demucs](https://github.com/facebookresearch/demucs) (MIT License)
- [Fun-CosyVoice3-0.5B](https://github.com/FunAudioLLM/CosyVoice) (Apache-2.0 License)
- [Gradio](https://github.com/gradio-app/gradio) (Apache-2.0 License)
- [FFmpeg](https://ffmpeg.org/) (LGPL / GPL)

---

## License

Released under the **[MIT License](LICENSE)**.
