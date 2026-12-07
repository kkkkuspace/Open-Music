# Open-Music · 极短参考音 RVC 唱歌模型训练方法 & 本地一键翻唱工作台

**简体中文** | [English](README_EN.md)

> **Few-Shot RVC Singing Voice Training Pipeline & Local One-Click 3-Stem Cover Studio**
>
> 从 **1 段约 10 秒干净参考音频** 出发，结合 **零样本 TTS 说话语料扩充 + SVC 6 首歌唱歌语料扩充 + 防换气电音清洗配方**，训练出唱歌自然、换气无金属电音的 RVC 歌声模型，并提供支持 **BS-RoFormer + Karaoke 三轨人声分层（主唱 + 和声 + 纯背景音）**、**每首严格单成品输出** 与 **一键清理过程文件** 的本地可视化工作台。

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#环境要求与安装)
[![Local Offline](https://img.shields.io/badge/Runtime-100%25%20Local%20Offline-orange.svg)](#快速上手)

---

## 工作台界面预览

### 1. 一键翻唱（三轨人声分层 + 纯 CPU 快速重混 + 一键清理过程文件）
![一键翻唱工作台](assets/studio_cover.png)

### 2. 语音变声（上传音频 / 浏览器麦克风录音）
![语音变声](assets/studio_speech.png)

### 3. 文字合成语音（Fun-CosyVoice3-0.5B + CAM++ 声纹质检）
![文字合成语音](assets/studio_tts.png)

---

## 核心特性

1. **三轨人声分层（彻底解决副歌和声混杂、重影与跑调）**
   - 内置 [studio/separate_stems.py](studio/separate_stems.py)，支持 **BS-RoFormer ep317 + Mel-Band RoFormer Karaoke** 级联三轨分离，将原曲精准拆为 **主唱干声 + 和声伴唱 + 纯器乐背景音**，仅把纯净主唱送入 RVC，杜绝多声部 F0 打架；
   - 提供 **3 种和声处理策略**，且均支持在 **⚡ 快速仅重混** 中十秒内纯 CPU 秒切对比：
     - **方案 A（推荐）**：保留分出的原和声并柔和压低（默认 `-4 dB`）混入，主唱干净、副歌饱满；
     - **方案 B（纯净独唱）**：完全去除和声，只保留 `RVC 主唱 + 纯背景音`；
     - **方案 C（全轨同声线）**：和声轨也单独过一遍 RVC 变声后压低混入；
   - 可选勾选 **✨ 主唱入模前去原唱混响（De-Reverb）**，适合大混响或现场版歌曲；也保留高清两轨（`BS-RoFormer`）与快速两轨（`htdemucs`）随时切换。
2. **极短素材也能训出能唱歌的 RVC 模型（完整方法论）**
   - **说话语料扩充**：提供 [18 段 4 声区情绪梯度中文文本](prompts/speech_corpus_18_zh.txt) 与自动化合成+CAM++声纹质检脚本 [scripts/01_synth_speech_corpus.py](scripts/01_synth_speech_corpus.py)（也可在 VoiceStudio 等本地工具逐段合成），产出约 7 分钟咬字清晰、覆盖中/高音与长韵母的说话语料。
   - **唱歌语料扩充**：用同一段参考音频通过零样本 SVC（如 Seed-VC 等）翻唱 5~6 首歌曲获取约 18 分钟旋律与真假声语料，与说话语料合并清洗，兼顾日常咬字与副歌高音张力。
3. **系统性解决「RVC 唱歌换气有电音」**
   - **训练集温柔清洗**（[scripts/02_prepare_dataset.py](scripts/02_prepare_dataset.py)）：采用 `75 Hz` 高通 + `-44 dB` 极温柔底噪门限，保留 `-40 ~ -26 dB` 的自然柔和呼吸声，不切碎气声、不喂入过重降噪伪影。
   - **防换气电音推理默认参数**：`RMVPE` + `volume_envelope=0.25` + `protect=0.33` + `index_rate=0.40`。
4. **规范单文件输出 + 过程文件隔离与一键清理**
   - 每翻唱一首歌，在 `outputs/songs/` 中**只输出唯一一条最终成品 `<歌名>.mp3`**（纯净直混，干净整洁）；
   - 所有供「⚡ 快速仅重混」复用的中间过程文件统一隔离在 `_cache_stems/`，网页端提供红色 **🗑️ 一键删除所有过程文件** 按键，一键释放磁盘空间且**绝不影响已生成的成品 MP3**。
5. **双击即开的本地可视化网页工作台（复用 Applio 现有 Gradio，8 GB 显存友好）**
   - 四标签页：**🎤 一键翻唱** / **🗣️ 语音变声（支持麦克风）** / **✍️ 文字合成语音（CosyVoice3 + CAM++）** / **📚 本地成品库**；
   - 所有 GPU 任务在独立子进程中执行，三轨每阶段自动清空显存，网页端常驻 **0 MB 显存**；8 GB 显卡自动启用 **22 秒低显存安全滑窗**（遭遇 CUDA OOM 自动降窗至 **14 秒**重试）。
6. **附赠无损专辑 ID3v2.3 标签与封面写入工具**
   - [scripts/tag_album_id3.py](scripts/tag_album_id3.py) 通过 FFmpeg `-c:a copy` 无损写入歌名、歌手、专辑、曲序与 800×800 正方形封面，并逐首校验音频流 MD5 比特级一致。

---

## 工作流总览

```mermaid
flowchart TD
    A["10 秒干净参考音频<br/>(本人或已获明确授权)"] --> B["TTS 合成 4 声区 18 段说话语料<br/>(CosyVoice3 / VoiceStudio)"]
    A --> C["SVC 零样本翻唱 6 首歌曲<br/>(Seed-VC 等)"]
    B --> D["温柔防电音清洗与质检<br/>scripts/02_prepare_dataset.py"]
    C --> D
    D --> E["Applio 训练 RVC 模型<br/>RefineGAN 32kHz / HiFi-GAN 40kHz"]
    E --> F["放入 models/ 目录"]
    F --> G["studio/launch_web_studio.bat<br/>三轨分层一键翻唱 / 语音变声 / 文字合成"]
    G --> H["outputs/songs/&lt;歌名&gt;.mp3 (唯一成品)<br/>过程分轨隔离在 _cache_stems/ 可一键清理"]
```

完整训练步骤、防换气电音原理与三轨分层说明请阅读 **[docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)**。

---

## 目录结构

```text
open_music/
├── README.md                         # 中文总览与快速上手
├── README_EN.md                      # 英文版 README
├── LICENSE                           # MIT 开源协议
├── .gitignore                        # 隐私与版权防护（屏蔽所有音视频、模型权重、缓存与本地配置）
├── .gitattributes                    # 统一跨平台换行符（锁定 Windows .bat 为 CRLF）
├── config.example.yaml               # 配置文件模板（复制到 config.yaml 使用）
├── assets/                           # 脱敏演示版工作台界面截图
│   ├── studio_cover.png
│   ├── studio_speech.png
│   └── studio_tts.png
├── docs/
│   ├── TRAINING_GUIDE.md             # 完整训练方法论、防换气电音与三轨分层指南
│   └── COMPLIANCE.md                 # 声音权、音乐版权、AI 标识与第三方协议说明
├── prompts/
│   └── speech_corpus_18_zh.txt       # 18 段 4 声区均衡说话语料文本模板
├── scripts/
│   ├── 01_synth_speech_corpus.py     # CosyVoice3 批量合成 18 段说话语料 + CAM++ 质检
│   ├── 02_prepare_dataset.py         # 说话 + 唱歌语料合并清洗、防电音门限与 QC 审计
│   └── tag_album_id3.py              # 无损写入 MP3 ID3v2.3 专辑标签与正方形封面
└── studio/
    ├── config_loader.py              # 统一配置加载器
    ├── separate_stems.py             # 三轨/两轨人声分层子进程（BS-RoFormer + Karaoke + De-Reverb / Demucs）
    ├── sing_song.py                  # 一键翻唱（单成品输出）& 纯 CPU 快速重混核心引擎
    ├── convert_speech.py             # 语音变声核心引擎
    ├── tts_worker.py                 # CosyVoice3 零样本合成独立子进程
    ├── web_studio.py                 # 本地 Gradio 4/5/6 四标签页可视化工作台
    ├── launch_web_studio.bat         # Windows 双击启动网页控制台
    ├── drag_cover_song.bat           # Windows 拖拽歌曲一键翻唱
    └── drag_convert_speech.bat       # Windows 拖拽录音一键变声
```

---

## 环境要求与安装

本项目本身是**纯轻量级 Python 胶水与工作台代码**，不打包第三方模型或大型依赖，直接复用您本地已安装的开源工具环境：

1. **[Applio](https://github.com/IAHispano/Applio)**（必需）：提供 RVC 训练/推理环境、Gradio、SciPy、SoundFile 与 `ffmpeg.exe`。
2. **[python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator)**（三轨分层推荐）和/或 **[Demucs](https://github.com/facebookresearch/demucs)**（快速两轨）：
   - 在独立 venv 或 Applio 环境中安装 `pip install "audio-separator[gpu]"`（用于 `BS-RoFormer` / `Mel-Band RoFormer Karaoke` / `De-Reverb`）及 `pip install demucs`；
   - 首次使用三轨分层时会自动下载分离权重至 `_sep_models/`（已被 `.gitignore` 忽略），之后全程离线运行。
3. **[Fun-CosyVoice3-0.5B](https://github.com/FunAudioLLM/CosyVoice)**（可选，仅文字合成与批量造说话语料需要）：按官方说明部署本地环境并下载权重。

---

## 快速上手

### 第 1 步：创建本地配置文件
复制模板 `config.example.yaml` 为 `config.yaml`（`config.yaml` 已被 `.gitignore` 忽略，不会被误传到 GitHub），填入您本机的引擎路径：

```yaml
engines:
  applio_dir: "D:/your/path/to/Applio"
  applio_python: "D:/your/path/to/Applio/env/python.exe"
  ffmpeg: "D:/your/path/to/Applio/ffmpeg.exe"
  separator_python: "D:/your/path/to/sep_venv/Scripts/python.exe"
  demucs_python: "D:/your/path/to/sep_venv/Scripts/python.exe"
  # 以下三项仅在需要文字合成语音（Tab 3）或批量合成说话语料时填写
  cosyvoice_dir: "D:/your/path/to/CosyVoice"
  cosyvoice_python: "D:/your/path/to/CosyVoice/.venv/Scripts/python.exe"
  cosyvoice_model_dir: "D:/your/path/to/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B"
```

### 第 2 步：放入您的 RVC 模型
将训练好的 `.pth` 权重和 `.index` 索引文件放入仓库根目录下的 `models/` 文件夹（支持建子文件夹分类，文件名含 `recommended` 会自动排在下拉框首位）。

### 第 3 步：启动本地可视化网页工作台
- **Windows 双击启动**：直接双击 `studio/launch_web_studio.bat`，就绪后自动打开默认浏览器 `http://127.0.0.1:7865`。
- **命令行启动（Windows / Linux / macOS）**：
  ```bash
  /path/to/applio/python studio/web_studio.py --inbrowser
  ```

### 第 4 步：命令行 / 拖拽快捷用法

```powershell
# 1) 三轨分层一键翻唱（方案 A：保留柔和原和声 -4 dB，仅输出唯一成品 outputs/songs/my_song.mp3）
python studio/sing_song.py "path/to/my_song.mp3" --sep-mode roformer3 --backing-mode keep --backing-db -4.0 --keep-stems

# 2) 纯 CPU 快速仅重混切换为「方案 B：彻底去除和声（纯净独唱）」（原地更新 outputs/songs/my_song.mp3）
python studio/sing_song.py --remix-only --vc-wav "_cache_stems/my_song_vc.wav" --inst "_cache_stems/my_song_no_vocals.wav" --backing-mode remove --stem-name my_song

# 3) 语音变声（跨性别可调整 --pitch，如 +10 或 +12）
python studio/convert_speech.py "path/to/my_voice.wav" --pitch 0

# 4) 无损写入 MP3 ID3v2.3 专辑标签与 800x800 封面
python scripts/tag_album_id3.py --mp3-dir "outputs/album/mix" --artist "My Voice" --album "Cover Collection" --cover "my_cover.jpg"
```

---

## 合规、隐私与版权声明（重要）

在使用本项目之前，请务必阅读完整的 **[docs/COMPLIANCE.md](docs/COMPLIANCE.md)**：

- **声音权与隐私**：仅允许对**您本人或已获得明确书面授权的声音**进行合成与模型训练，严禁用于冒充他人、欺诈、诽谤或任何违法违规用途。
- **音乐版权**：训练素材与翻唱作品仅限个人学习与技术研究，未经词曲及录音版权方授权，请勿公开发布传播或用于商业盈利。
- **AI 内容标识**：公开发布 AI 生成语音或翻唱作品时，请遵守当地法规清晰标注“AI 语音合成 / AI 翻唱”。
- **仓库清洁**：本仓库不包含任何个人音频、模型权重或受版权保护的歌曲文件，请勿将私密素材提交至公开仓库。

---

## 致谢（Credits）

本项目站在以下优秀开源项目的肩膀上（仅以子进程/外部工具方式调用，各自遵循原项目开源协议）：

- [Applio](https://github.com/IAHispano/Applio) / RVC (MIT License)
- [python-audio-separator](https://github.com/nomadkaraoke/python-audio-separator) (`BS-RoFormer` / `Mel-Band RoFormer Karaoke`) (MIT License)
- [Demucs](https://github.com/facebookresearch/demucs) (MIT License)
- [Fun-CosyVoice3-0.5B](https://github.com/FunAudioLLM/CosyVoice) (Apache-2.0 License)
- [Gradio](https://github.com/gradio-app/gradio) (Apache-2.0 License)
- [FFmpeg](https://ffmpeg.org/) (LGPL / GPL)

---

## License

本项目代码与文档基于 **[MIT License](LICENSE)** 开源。
