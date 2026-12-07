# Open-Music · 极短参考音 RVC 唱歌模型训练方法 & 本地一键翻唱工作台

**简体中文** | [English](README_EN.md)

> **Few-Shot RVC Singing Voice Training Pipeline & Local One-Click Cover Studio**
>
> 从 **1 段约 10 秒干净参考音频** 出发，结合 **零样本 TTS 说话语料扩充 + SVC 6 首歌唱歌语料扩充 + 防换气电音清洗与推理配方**，训练出唱歌自然、换气无金属电音的 RVC 歌声模型，并提供双击即开的本地可视化翻唱 / 变声 / 语音合成工作台。

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](#环境要求与安装)
[![Local Offline](https://img.shields.io/badge/Runtime-100%25%20Local%20Offline-orange.svg)](#快速上手)

---

## 工作台界面预览

### 1. 一键翻唱 & 纯 CPU 快速重混
![一键翻唱工作台](assets/studio_cover.png)

### 2. 语音变声（上传音频 / 浏览器麦克风录音）
![语音变声](assets/studio_speech.png)

### 3. 文字合成语音（Fun-CosyVoice3-0.5B + CAM++ 声纹质检）
![文字合成语音](assets/studio_tts.png)

---

## 核心特性

1. **极短素材也能训出能唱歌的 RVC 模型（完整方法论）**
   - **说话语料扩充**：提供 [18 段 4 声区情绪梯度中文文本](prompts/speech_corpus_18_zh.txt) 与自动化合成+CAM++声纹质检脚本 [scripts/01_synth_speech_corpus.py](scripts/01_synth_speech_corpus.py)（也可在 VoiceStudio 等本地工具逐段合成），产出约 7 分钟咬字清晰、覆盖中/高音与长韵母的说话语料。
   - **唱歌语料扩充**：用同一段参考音频通过零样本 SVC（如 Seed-VC 等）翻唱 5~6 首歌曲获取约 18 分钟旋律与真假声语料，与说话语料合并清洗，兼顾日常咬字与副歌高音张力。
2. **直击痛点：系统性解决「RVC 唱歌换气有电音」**
   - **训练集温柔清洗**（[scripts/02_prepare_dataset.py](scripts/02_prepare_dataset.py)）：采用 `75 Hz` 高通 + `-44 dB` 极温柔底噪门限，保留 `-40 ~ -26 dB` 的自然柔和呼吸声，不切碎气声、不喂入过重降噪伪影。
   - **防换气电音推理默认参数**：`RMVPE` + `volume_envelope=0.25` + `protect=0.33` + `index_rate=0.40`。
   - **Abbey Road 换气避让棚级混响**：`420~5400 Hz` 带通板式轻混响，并在弱气声/换气段自动把混响发送量压低至 `15%`，不放大呼吸声与齿音。
3. **双击即开的本地可视化网页工作台（复用 Applio 现有 Gradio，零新装依赖）**
   - **🎤 一键翻唱**：拖入任意 `.mp3 / .wav / .flac / .m4a / .mp4`，自动完成 Demucs 分离 → 防电音预处理 → RVC 推理 → 同步产出 **棚级轻混响版 / 干声直混版 / 纯人声清唱版**，并支持 **⚡ 纯 CPU 快速仅重混**（调混响与伴奏音量无需重跑分离与 RVC）。
   - **🗣️ 语音变声**：支持上传录音或浏览器麦克风实时录音变声。
   - **✍️ 文字合成语音**：调用本地开源 `Fun-CosyVoice3-0.5B` 零样本合成语音，自动回显时长、语速、尾音体检与 **CAM++ 声纹相似度**，可选 RVC 二次润色。
   - **📚 本地成品库**：一键点播本地曲库与历史输出。
4. **8 GB 显存友好（RTX 4060 实测稳定）**
   - 所有 GPU 任务在独立子进程中执行，网页端常驻 **0 MB 显存**；
   - 8 GB 显卡自动启用 **22 秒低显存安全滑窗**（`x_pad=1s` 拼接无损），并在遭遇 CUDA OOM 时自动清显存降窗至 **14 秒**重试。
5. **附赠无损专辑 ID3v2.3 标签与封面写入工具**
   - [scripts/tag_album_id3.py](scripts/tag_album_id3.py) 通过 FFmpeg `-c:a copy` 无损写入歌名、歌手、专辑、曲序与 800×800 正方形封面，并逐首校验音频流 MD5 比特级一致。

---

## 工作流总览

```mermaid
flowchart TD
    A["10 秒干净参考音频<br/>(本人或已获明确授权)"] --> B["TTS 合成 4 声区 18 段说话语料<br/>(CosyVoice3 / VoiceStudio)"]
    A --> C["SVC 零样本翻唱 6 首歌曲<br/>(Seed-VC 等)"]
    B --> D["统一清洗与质检<br/>scripts/02_prepare_dataset.py"]
    C --> D
    D --> E["Applio 训练 RVC 模型<br/>RefineGAN 32kHz / HiFi-GAN 40kHz"]
    E --> F["放入 models/ 目录"]
    F --> G["studio/launch_web_studio.bat<br/>一键翻唱 / 语音变声 / 文字合成"]
```

完整训练步骤、参数原理与踩坑细节请阅读 **[docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)**。

---

## 目录结构

```text
open_music/
├── README.md                         # 中文总览与快速上手
├── README_EN.md                      # 英文版 README
├── LICENSE                           # MIT 开源协议
├── .gitignore                        # 隐私与版权防护（屏蔽所有音视频、模型权重与本地配置）
├── .gitattributes                    # 统一跨平台换行符（锁定 Windows .bat 为 CRLF）
├── config.example.yaml               # 配置文件模板（复制到 config.yaml 使用）
├── assets/                           # 脱敏演示版工作台界面截图
│   ├── studio_cover.png
│   ├── studio_speech.png
│   └── studio_tts.png
├── docs/
│   ├── TRAINING_GUIDE.md             # 完整训练方法论与防换气电音指南
│   └── COMPLIANCE.md                 # 声音权、音乐版权、AI 标识与第三方协议说明
├── prompts/
│   └── speech_corpus_18_zh.txt       # 18 段 4 声区均衡说话语料文本模板
├── scripts/
│   ├── 01_synth_speech_corpus.py     # CosyVoice3 批量合成 18 段说话语料 + CAM++ 质检
│   ├── 02_prepare_dataset.py         # 说话 + 唱歌语料合并清洗、防电音门限与 QC 审计
│   └── tag_album_id3.py              # 无损写入 MP3 ID3v2.3 专辑标签与正方形封面
└── studio/
    ├── config_loader.py              # 统一配置加载器
    ├── sing_song.py                  # 一键翻唱 & 纯 CPU 快速重混核心引擎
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
2. **[Demucs](https://github.com/facebookresearch/demucs)**（一键翻唱必需）：可在 Applio 环境或独立 venv 中执行 `pip install demucs` 并预缓存 `htdemucs` 权重。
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
  demucs_python: "D:/your/path/to/demucs_venv/Scripts/python.exe"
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
# 1) 拖拽歌曲到 studio/drag_cover_song.bat，或命令行一键翻唱
python studio/sing_song.py "path/to/my_song.mp3" --keep-stems

# 2) 纯 CPU 快速仅重混（调混响湿度与伴奏音量，不重跑 Demucs 与 RVC）
python studio/sing_song.py --remix-only --vc-wav "outputs/songs/my_song_model_vc.wav" --inst "outputs/songs/my_song_no_vocals.wav" --reverb-wet 0.21 --inst-db -1.0

# 3) 语音变声（跨性别可调整 --pitch，如 +10 或 +12）
python studio/convert_speech.py "path/to/my_voice.wav" --pitch 0

# 4) 无损写入 MP3 ID3v2.3 专辑标签与 800x800 封面
python scripts/tag_album_id3.py --mp3-dir "outputs/album/mix_studio" --artist "My Voice" --album "Cover Collection" --cover "my_cover.jpg"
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
- [Demucs](https://github.com/facebookresearch/demucs) (MIT License)
- [Fun-CosyVoice3-0.5B](https://github.com/FunAudioLLM/CosyVoice) (Apache-2.0 License)
- [Gradio](https://github.com/gradio-app/gradio) (Apache-2.0 License)
- [FFmpeg](https://ffmpeg.org/) (LGPL / GPL)

---

## License

本项目代码与文档基于 **[MIT License](LICENSE)** 开源。
