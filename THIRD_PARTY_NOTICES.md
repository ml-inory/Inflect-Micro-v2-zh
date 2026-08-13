# Third-Party Notices

This project builds on the work of several open-source projects and public
datasets. We are deeply grateful to their authors and contributors.

## Model Architecture

### Inflect-Micro-v2
- Author: [owensong](https://huggingface.co/owensong)
- Repository: https://huggingface.co/owensong/Inflect-Micro-v2
- License: Apache-2.0
- Used for: the acoustic model architecture (VITS-style text-to-mel with a
  compact alias-free decoder; we replaced the waveform decoder with a frame-rate
  mel head and trained from scratch on Chinese data).

### NVIDIA BigVGAN / HiFi-GAN
- Authors: Sang-gil Lee, Wei Ping, Boris Ginsburg, Bryan Catanzaro, Sungroh Yoon
- Repository: https://github.com/NVIDIA/BigVGAN
- License: MIT
- Used for: the neural vocoder (mel-to-waveform), both the pretrained
  `bigvgan_base_24khz_100band` weights used in deployment and the
  vocoder-aware adversarial training in `train.py`.

## Speech Data

### AiShell-3 (OpenSLR)
- Corpus: AISHELL-3, a large-scale Mandarin TTS corpus (44.1 kHz, 85 hours,
  218 speakers)
- Source: https://www.openslr.org/resources/93/
- License: AISHELL-3 license (research use), see the corpus page for details.

## Synthetic Data Generation

### CosyVoice 2 (FunAudioLLM / Alibaba)
- Authors: FunAudioLLM
- Repository: https://github.com/FunAudioLLM/CosyVoice
- Model: CosyVoice2-0.5B (https://modelscope.cn/models/iic/CosyVoice2-0.5B)
- License: Apache-2.0
- Used for: generating clean single-speaker training audio (the official
  `zero_shot_prompt.wav` voice) used to fine-tune the female voice.

## Edge Deployment Toolchain

### AXERA Pulsar2
- Vendor: AXERA Tech
- Used for: compiling the BigVGAN vocoder to AX650 NPU (`axmodel`) with int8
  quantization.

### SenseVoice (ASR evaluation)
- Authors: FunAudioLLM / Alibaba
- Model: `iic/SenseVoiceSmall`
- License: Apache-2.0
- Used for: automated intelligibility evaluation (CER) of synthesized audio.

## Other Libraries
- PyTorch (BSD-3-Clause), onnxruntime (MIT), librosa (ISC), pyworld (MIT),
  pypinyin (MIT), scipy (BSD-3-Clause), soundfile (BSD-3-Clause),
  numpy (BSD-3-Clause).
