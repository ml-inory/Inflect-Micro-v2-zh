# 训练细节与踩坑记录

## 依赖安装

### 训练/推理

```bash
conda create -n tts python=3.12 -y && conda activate tts
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install onnxruntime numpy soundfile librosa pypinyin pyworld scipy
pip install modelscope funasr  # 评估用 SenseVoice
```

### CosyVoice2（数据生成）

CosyVoice2 依赖链较长，以下是在 Python 3.12 环境的修复记录：

```bash
git clone https://github.com/FunAudioLLM/CosyVoice.git
git clone https://github.com/shivammehta25/Matcha-TTS.git

pip install HyperPyYAML omegaconf conformer diffusers lightning x-transformers \
            pyworld gdown hydra-core networkx rich inflect wget openai-whisper \
            jieba transformers==4.51.3

# torchvision 必须与 torch 匹配（torch 2.9.1 → torchvision 0.24.1+cu128）
pip install "torchvision==0.24.1+cu128" --index-url https://download.pytorch.org/whl/cu128 --no-deps

# 使用时不安装 matcha（源码引用）
export PYTHONPATH=<repo>/downloads/CosyVoice:<repo>/downloads/Matcha-TTS
```

两个源码 patch（Python 3.12 兼容）：

1. `cosyvoice/utils/file_utils.py` 的 `load_wav()`：用 soundfile 替代
   `torchaudio.load`（torchaudio 2.9 强制 torchcodec，库不匹配）
2. 注意 soundfile 版本冲突：卸载用户级 `~/.local` 的 0.14.0，用 conda 的 0.13.1

## 配置说明

### `config_zh_bigvgan.json`（基础训练）

```jsonc
{
  "data": { "n_mel_channels": 100, "mel_style": "bigvgan", ... },  // 100-band BigVGAN mel
  "model": { "mel_head": true, ... },                              // 帧级 mel 解码头
  "loss":  { "mel_lambda": 45.0, "kl_lambda": 1.0, "dur_lambda": 1.0 }
}
```

- `mel_head: true` 启用 mel 解码头（替代波形解码器）
- `mel_style: bigvgan` 指定预处理用 librosa slaney 滤波组（与 BigVGAN 输入一致）

### `config_cosyvoice_*_gan.json`（微调）

```jsonc
{
  "loss":  { "adv_lambda": 2.0, "fm_lambda": 3.0, "silence_weight": 5.0 },
  "model": { "tail_bias": 0.4 },
  "train": { "batch_size": 8, "learning_rate": 1e-5 }  // batch 8 防 GAN OOM
}
```

- `adv_lambda`/`fm_lambda`：声码器感知对抗训练（mel→冻结 BigVGAN→波形→MPD/MSD）
- `tail_bias=0.4`：40% 训练段采样句尾（句尾 duration/mel 学习不足的修复）
- `batch_size=8`：GAN 训练显存需求大（BigVGAN 渲染 + 判别器），32 会 OOM

## 关键设计决策

### 为什么不用英文权重微调

原版官方文档明确"增加语言 Not supported"；实测英文权重 + 中文音素会 prior
collapse（m_p std 0.24 vs z_p 0.80）。因此从零训练。

### 为什么换 BigVGAN 声码器

原版 Inflect-Micro 的小波形解码器渲染中文 mel 高频细节不足（用户听感"糊"）。
预训练 BigVGAN base（14M，24kHz/100band）对真实中文 mel 近乎无损重建
（mel L1 0.14，zcr 与高频能量几乎一致），且 int8 可上 NPU。

### 数据选择：为什么用 AiShell-3 + CosyVoice

- AiShell-1 是 16kHz 源，升到 24k 后 >8kHz 能量仅 0.02%（物理无高频）→ 声音"糊"
- AiShell-3 是 44.1kHz 源（>8kHz 能量 8.3%），保留真实高频
- CosyVoice 官方音色生成的数据比原始录音更干净（高频平坦度 0.52 vs 0.71），
  且音色一致（单说话人微调）

## 常见问题

### Q: 合成"一顿一顿"

模型对音节时长预测偏长（220ms vs 参考 180ms）。修复：推理 `length_scale`
（女 0.7 / 男 0.85，烘焙进 ONNX）。

### Q: 尾字被吞

模型对句尾音节 duration 预测偏短（"区"字 11 帧 vs 参考 43 帧）。修复：
`tail_stretch()` 句尾 mel 20→45 帧拉伸。这是推理层修复；训练层 `tail_bias`
已缓解但未根治（duration 监督来自 attention，不受段采样影响）。

### Q: 音调不对（女声 400Hz）

CosyVoice 克隆时如果 prompt 音频 F0 异常（如 120Hz 低音文件），输出音调失控。
`pick_prompt()` 已加 F0 范围过滤（女 150-350Hz / 男 80-200Hz）。
