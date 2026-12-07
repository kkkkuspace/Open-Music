# Open-Music · Few-Shot RVC Singing Training Pipeline & Local One-Click Cover Studio

**English** | [简体中文](README.md)

> Turn a **single ~10-second clean reference recording** into a natural, breath-artifact-free RVC singing & speech model using **zero-shot TTS multi-register speech expansion + SVC 6-song singing corpus expansion + gentle breath-preserving preprocessing**, paired with a **double-click local Gradio Web Studio** for one-click song covers, speech conversion, and zero-shot TTS.

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#prerequisites)
[![Local Offline](https://img.shields.io/badge/Runtime-100%25%20Local%20Offline-orange.svg)](#quick-start)

---

## Web Studio Preview

### 1. One-Click Singing Cover & Fast CPU Remix
![One-Click Singing Cover Studio](assets/studio_cover.png)

### 2. Speech Voice Conversion (File Upload + Live Microphone)
![Speech Voice Conversion](assets/studio_speech.png)

### 3. Zero-Shot Text-to-Speech (Fun-CosyVoice3-0.5B + CAM++ QC)
![Zero-Shot Text-to-Speech](assets/studio_tts.png)

---

## Key Features

1. **Few-Shot RVC Singing Model Methodology (~10s Reference → Full Singing & Speech Corpus)**
   - **Speech Corpus Expansion**: Includes a balanced [18-paragraph, 4-register Chinese prompt script](prompts/speech_corpus_18_zh.txt) and an automated CosyVoice3 batch synthesizer with CAM++ speaker-similarity & tail-cutoff QC ([scripts/01_synth_speech_corpus.py](scripts/01_synth_speech_corpus.py)) — or synthesize segment-by-segment in VoiceStudio / any local TTS UI — yielding ~7 minutes of crisp everyday timbre, bright upper-register vowels, and full sustained finals.
   - **Singing Corpus Expansion**: Use the exact same reference clip with a zero-shot SVC tool (such as Seed-VC) to cover 5–6 diverse songs (~18 minutes of singing melody, vibrato, and chest/head transitions), then clean and combine with the speech corpus for balanced speaking and singing performance.
2. **Systematically Eliminates Metallic Singing Breath Artifacts**
   - **Gentle Dataset Conditioning** ([scripts/02_prepare_dataset.py](scripts/02_prepare_dataset.py)): Applies a `75 Hz` high-pass filter + ultra-gentle `-44 dB` sub-floor gate (`agate=threshold=0.0063:ratio=2.5`), removing dead silence bleed while preserving natural `-40 to -26 dB` unvoiced breaths intact (avoiding chopped/over-denoised breath artifacts that cause RVC to learn metallic noise).
   - **Anti-Breath-Artifact Inference Defaults**: `RMVPE` + `volume_envelope=0.25` + `protect=0.33` + `index_rate=0.40`.
   - **Abbey-Road Breath-Ducked Studio Plate Reverb**: Band-limited (`420–5400 Hz`) synthetic plate reverb whose wet send automatically ducks to `15%` on quiet breath passages (`-34 to -24 dBFS`), giving studio polish without amplifying breathing or sibilance.
3. **Double-Click Local Gradio Web Studio (Zero Extra Packages — Reuses Applio's Gradio)**
   - **🎤 One-Click Singing Cover**: Drag and drop any `.mp3 / .wav / .flac / .m4a / .mp4` track → automatic Demucs separation → breath-preserving conditioning → RVC inference → exports **Studio Plate Reverb Mix**, **Dry Mix**, and **Pure Acappella** (320 kbps MP3), plus **⚡ Fast CPU Remix** to tweak reverb & backing balance without re-running Demucs or RVC.
   - **🗣️ Speech Voice Conversion**: Upload recordings or record directly from your browser microphone with quick semitone presets.
   - **✍️ Zero-Shot Text-to-Speech**: Runs local `Fun-CosyVoice3-0.5B` with automatic sentence chunking, speaking-rate / tail QC, CAM++ cosine speaker similarity readout, and optional RVC polish pass.
   - **📚 Local Library Browser**: Instant playback and folder navigation across generated songs, speech conversions, TTS clips, and albums.
4. **8 GB VRAM Friendly (Verified on RTX 4060 Laptop 8 GB)**
   - Every GPU workload (Demucs, RVC, CosyVoice3) runs inside an isolated one-shot subprocess guarded by a GPU lock — **0 MB idle VRAM** in the web server and zero VRAM leaks across tabs.
   - Automatically applies a **22-second low-VRAM sliding window** (`x_pad=1s` crossfade preserved, zero audio quality loss) on ≤8 GB GPUs, with automatic **CUDA OOM cache-clear & 14-second window retry**.
5. **Lossless ID3v2.3 Album Tagger & Square Cover Embedder**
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
    F --> G["studio/launch_web_studio.bat<br/>One-Click Cover / Speech VC / Zero-Shot TTS"]
```

For full training recipes, anti-breath-artifact analysis, and parameter tuning notes, see **[docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)** (Chinese).

---

## Repository Structure

```text
open_music/
├── README.md                         # Chinese README
├── README_EN.md                      # English README
├── LICENSE                           # MIT License
├── .gitignore                        # Strict privacy & copyright shield (blocks audio/video/weights/local config)
├── .gitattributes                    # Enforces LF for code/docs and CRLF for Windows .bat launchers
├── config.example.yaml               # Configuration template (copy to config.yaml locally)
├── assets/                           # Clean demo Web Studio screenshots (no personal data)
│   ├── studio_cover.png
│   ├── studio_speech.png
│   └── studio_tts.png
├── docs/
│   ├── TRAINING_GUIDE.md             # Full training methodology & anti-breath-artifact guide
│   └── COMPLIANCE.md                 # Voice rights, music copyright, AI labeling & third-party licenses
├── prompts/
│   └── speech_corpus_18_zh.txt       # 18-paragraph 4-register balanced Chinese speech corpus template
├── scripts/
│   ├── 01_synth_speech_corpus.py     # Batch CosyVoice3 speech corpus generator + CAM++ QC
│   ├── 02_prepare_dataset.py         # Speech + singing corpus cleaner & QC audit
│   └── tag_album_id3.py              # Lossless FFmpeg ID3v2.3 album tagger & cover embedder
└── studio/
    ├── config_loader.py              # Unified YAML/env config loader
    ├── sing_song.py                  # One-click singing cover & fast CPU remix engine
    ├── convert_speech.py             # Speech voice conversion engine
    ├── tts_worker.py                 # Isolated Fun-CosyVoice3-0.5B subprocess worker
    ├── web_studio.py                 # Local Gradio 4/5/6 four-tab visual console
    ├── launch_web_studio.bat         # Windows double-click Web Studio launcher
    ├── drag_cover_song.bat           # Windows drag-and-drop singing cover launcher
    └── drag_convert_speech.bat       # Windows drag-and-drop speech VC launcher
```

---

## Prerequisites

This repository contains **lightweight glue code, DSP mastering, and documentation only** — no third-party binaries or model weights are bundled. Install the following local open-source tools separately:

1. **[Applio](https://github.com/IAHispano/Applio)** *(required)* — provides RVC training/inference, Gradio, SciPy, SoundFile, and `ffmpeg`.
2. **[Demucs](https://github.com/facebookresearch/demucs)** *(required for one-click cover)* — install `demucs` in Applio's Python env or a separate venv and cache `htdemucs`.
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
  demucs_python: "D:/your/path/to/demucs_venv/Scripts/python.exe"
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
# 1) Drag a song onto studio/drag_cover_song.bat, or run CLI one-click cover
python studio/sing_song.py "path/to/my_song.mp3" --keep-stems

# 2) Fast CPU remix (adjust reverb wet & backing gain without re-running Demucs/RVC)
python studio/sing_song.py --remix-only --vc-wav "outputs/songs/my_song_model_vc.wav" --inst "outputs/songs/my_song_no_vocals.wav" --reverb-wet 0.21 --inst-db -1.0

# 3) Speech voice conversion (adjust --pitch e.g. +10 or +12 for cross-gender conversion)
python studio/convert_speech.py "path/to/my_voice.wav" --pitch 0

# 4) Losslessly tag an MP3 album folder with ID3v2.3 + 800x800 cover art
python scripts/tag_album_id3.py --mp3-dir "outputs/album/mix_studio" --artist "My Voice" --album "Cover Collection" --cover "my_cover.jpg"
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
- [Demucs](https://github.com/facebookresearch/demucs) (MIT License)
- [Fun-CosyVoice3-0.5B](https://github.com/FunAudioLLM/CosyVoice) (Apache-2.0 License)
- [Gradio](https://github.com/gradio-app/gradio) (Apache-2.0 License)
- [FFmpeg](https://ffmpeg.org/) (LGPL / GPL)

---

## License

Released under the **[MIT License](LICENSE)**.
