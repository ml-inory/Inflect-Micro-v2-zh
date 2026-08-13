# Inflect-Micro-v2-zh

从零训练的中文 TTS：基于 [Inflect-Micro-v2](https://huggingface.co/owensong/Inflect-Micro-v2)
架构（Apache-2.0）+ [NVIDIA BigVGAN](https://github.com/NVIDIA/BigVGAN) 声码器（MIT），
可在 **AX650 系列 NPU 芯片**上实时部署（CPU + NPU 混合架构，RTF ~0.15-0.19）。

## 亮点

- **小模型**：声学模型仅 6.7M 参数（文本 → 100-band mel），声码器为预训练 BigVGAN base（14M）
- **可懂度高**：SenseVoice 8 句测试，女声 CER 0.075 / 男声 CER 0.108
- **可部署**：声学模型 CPU fp32 + 声码器 NPU int8（AX650N 实测 RTF 0.15-0.19，约 6x 实时）
- **音质优化**：CosyVoice 官方音色微调 + 声码器感知对抗训练（GAN）+ 句尾时长修复
- **长文本支持**：自动分句 + 声码器分块拼接（重叠交叉淡化）

> 原版模型结构与细节见 [Inflect-Micro-v2](https://huggingface.co/owensong/Inflect-Micro-v2)。
> 本仓库从零训练中文（不继承英文权重），并将 VITS 波形解码器替换为帧级 mel 解码头。

## 快速开始（推理）

### 1. 环境

```bash
conda create -n tts python=3.12 -y && conda activate tts
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install onnxruntime numpy soundfile librosa pypinyin pyworld scipy

# Cython 扩展（monotonic_align_core）：仓库附 cp312 版（runtime/*.so）。
# 其他 Python 版本需自行编译：cd runtime && python setup.py build_ext --inplace
```

### 2. 准备模型文件

模型权重较大，不入库。两种方式：

- **自行训练**：按下方「训练流程」产出 `checkpoints_cosyvoice_female_gan/inference_step_epoch_690.pt`
- 或从你的训练产物中导出 ONNX（见「导出」）

```bash
# 导出声学模型 ONNX（女声 ls0.7 / 男声 ls0.85，max_mel=1024 加速版）
python export_acoustic.py --config config_zh_bigvgan.json \
  --checkpoint checkpoints_cosyvoice_female_gan/inference_step_epoch_690.pt \
  --output export/acoustic_female.onnx --length_scale 0.7 --max_mel 1024
python export_acoustic.py --config config_zh_bigvgan.json \
  --checkpoint checkpoints_cosyvoice_male_gan/inference_step_epoch_690.pt \
  --output export/acoustic_male.onnx --length_scale 0.85 --max_mel 1024

# 导出/下载 BigVGAN（预训练权重从 HF 获取）
python export_bigvgan.py --vocoder bigvgan_base --output export/bigvgan_base.onnx
```

### 3. 合成（本机 CPU，全 fp32）

```bash
python infer_onnx.py --text "你好世界，今天天气真不错，适合出去散步。" \
  --acoustic export/acoustic_female.onnx \
  --vocoder export/bigvgan_base.onnx \
  --output out.wav
```

## 训练流程（完整可复现）

### 阶段 0：数据准备

**AiShell-3**（85h / 218 说话人 / 44.1kHz）：

```bash
mkdir -p data/aishell3_hf && cd data/aishell3_hf
wget https://www.openslr.org/resources/93/data_aishell3.tgz
tar zxvf data_aishell3.tgz
```

选择 10 男 + 10 女说话人（本仓库使用 `SSB0609`/`SSB0482`/`SSB0145` 等，
见 `filelists_bigvgan_a3/`），用 `prep_aishell3_subset.py` 预处理：

```bash
# 输入: data/aishell3_hf/train/wav/<SPK>/*.wav + content.txt
python prep_aishell3_subset.py   # 产出 data/aishell3_24k/ + filelists_bigvgan_a3/
```

预处理：44.1kHz → 24kHz 重采样 + 100-band BigVGAN 同款 mel
（librosa slaney 滤波组，与预训练声码器输入严格一致）。

### 阶段 1：基础训练（文本 → mel，mel_head 架构）

```bash
python train.py --config config_zh_bigvgan.json \
  --checkpoint checkpoints_bigvgan/checkpoint_base300.pt \
  --resume checkpoints_bigvgan/checkpoint_base300.pt \
  --output_dir checkpoints_bigvgan --device cuda:0 --epochs 300
```

- lr 2e-4，300 epochs（20 说话人 AiShell-3 数据，约 9.6k 步）
- 损失：mel L1（100-band）+ KL + duration
- 产出：`checkpoints_bigvgan/checkpoint_base300.pt`（阶段 2/3 的起点）

### 阶段 2：CosyVoice 数据生成（音质优化，可选但推荐）

用 CosyVoice2 生成**干净的单说话人**音频（比 AiShell-3 原始录音更干净、
节奏更自然）：

```bash
# 1. 安装 CosyVoice2（Python 3.10+，详见 docs/TRAINING.md 的依赖修复记录）
git clone https://github.com/FunAudioLLM/CosyVoice.git downloads/CosyVoice
cd downloads/CosyVoice && mkdir -p pretrained_models
python -c "from modelscope import snapshot_download; snapshot_download('iic/CosyVoice2-0.5B', local_dir='pretrained_models/CosyVoice2-0.5B')"

# 2. 生成 150 条/音色（女声用官方音色 zero_shot_prompt.wav，男声用 SSB0609 克隆）
cd ../..
PYTHONPATH=downloads/CosyVoice:downloads/Matcha-TTS \
  python gen_cosyvoice_data.py --gender female --num 150 --device cuda:0
PYTHONPATH=downloads/CosyVoice:downloads/Matcha-TTS \
  python gen_cosyvoice_data.py --gender male --num 150 --device cuda:0

# 3. 预处理（24k + 100-band mel + 短音频过滤）
python prep_cosyvoice.py
```

> 坑：AiShell-3 个别 prompt 文件 F0 异常（如 SSB01450006 仅 120Hz）会导致
> CosyVoice 克隆音调失控（输出 400Hz）；`pick_prompt()` 已加 F0 过滤。

### 阶段 3：音色微调（GAN + 句尾采样）

```bash
# 女声（官方音色）：adv=2.0 fm=3.0 tail_bias=0.4 lr=1e-5
python train.py --config config_cosyvoice_female_gan.json \
  --checkpoint checkpoints_bigvgan/checkpoint_base300.pt \
  --resume checkpoints_bigvgan/checkpoint_base300.pt \
  --output_dir checkpoints_cosyvoice_female_gan --device cuda:0 --epochs 700

# 男声（SSB0609 克隆）
python train.py --config config_cosyvoice_male_gan.json \
  --checkpoint checkpoints_bigvgan/checkpoint_base300.pt \
  --resume checkpoints_bigvgan/checkpoint_base300.pt \
  --output_dir checkpoints_cosyvoice_male_gan --device cuda:1 --epochs 700
```

关键设计（`train.py`）：
- **声码器感知对抗训练**：mel → 冻结 BigVGAN → 波形 → MPD/MSD 判别，
  让模型学习自然的微韵律（解决"机械感"）
- **`tail_bias=0.4`**：40% 训练段采样句尾（解决句尾 duration/mel 学习不足）
- **`--epochs` 覆盖**：resume 后继续训练用 `--epochs 700`（配置里是总目标）

### 阶段 4：推理后处理（音质关键）

`infer_board.py` / `infer_onnx.py` 自动应用：

- **`length_scale`**：女 0.7 / 男 0.85（烘焙进 ONNX）——音节时长贴近自然
- **`mel_soft_gate()`**：压平预测 mel 的弱帧（消除静音段底噪）
- **`tail_stretch()`**：句尾 mel 20→45 帧拉伸——模型对句尾音节 duration
  预测偏短（如"区"字 11 帧 vs 参考 43 帧），拉伸后尾字清晰

## 推理速度（AX650N 实测）

| 输入 | acoustic(CPU) | vocoder(NPU) | 总耗时 | RTF |
|---|---|---|---|---|
| 短句 | 0.30s | 0.30s | 0.62-0.65s | 0.15-0.19 |
| 长句（分块） | 0.30s | 0.61s | 0.93s | 0.17 |

## AX 部署

见 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。要点：

- **acoustic 必须 CPU fp32**：VITS 的 flow/duration 对 NPU 8/16bit 量化
  系统性敏感（int8/BRecQ/U16 全部验证失败，见 `docs/RESEARCH.md`）
- **BigVGAN 上 NPU int8**：用 `pulsar2/pulsar2_bigvgan.json` + Pulsar2 7.0 编译
- 混合部署：`infer_board.py`（板上脚本，acoustic CPU + vocoder NPU）

## 评估

```bash
python eval_sensevoice.py --config config_zh_bigvgan.json \
  --checkpoint_dir checkpoints_cosyvoice_female_gan --target_cer 0.3
```

## 目录结构

```
├── train.py                 # 训练（mel_head + GAN + tail_bias）
├── preprocess.py            # AiShell 预处理（mel 计算）
├── prep_aishell3_subset.py  # AiShell-3 子集预处理
├── gen_cosyvoice_data.py    # CosyVoice 数据生成
├── prep_cosyvoice.py        # CosyVoice 数据预处理
├── export_acoustic.py       # 声学模型 ONNX 导出
├── export_bigvgan.py        # BigVGAN ONNX 导出
├── infer_onnx.py            # 本机 ONNX 合成
├── infer_board.py           # AX 板合成（CPU+NPU 混合）
├── runtime/                 # VITS 模型定义（MelHead 等）
├── cn_frontend/             # 中文音素前端
├── pulsar2/                 # Pulsar2 编译配置
├── config_zh_bigvgan.json   # 基础训练配置
├── config_cosyvoice_*_gan.json # 男女微调配置
├── docs/                    # 详细文档
└── THIRD_PARTY_NOTICES.md   # 第三方致谢
```

## 致谢

- [owensong/Inflect-Micro-v2](https://huggingface.co/owensong/Inflect-Micro-v2)
  —— 架构与训练范式（Apache-2.0）
- [NVIDIA BigVGAN](https://github.com/NVIDIA/BigVGAN) —— 预训练声码器（MIT）
- [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice) —— 数据生成（Apache-2.0）
- [OpenSLR AiShell-3](https://www.openslr.org/resources/93/) —— 中文语料
- AXERA Pulsar2 —— AX 芯片部署工具链

完整清单见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## License

[Apache-2.0](LICENSE)（与原版 Inflect-Micro-v2 一致）。
