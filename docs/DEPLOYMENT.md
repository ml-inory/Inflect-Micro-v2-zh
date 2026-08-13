# AX 芯片部署指南

## 部署架构（CPU + NPU 混合）

| 组件 | 模型 | 运行位置 | 精度 | 说明 |
|---|---|---|---|---|
| 声学模型（text→mel） | `acoustic_*.onnx` | CPU（onnxruntime） | fp32 | int8/U16/BRecQ 量化全部不可用（见下） |
| 声码器（mel→wav） | `bigvgan_base.axmodel` | NPU（axengine） | int8 | 已编译，量化后可懂 |

## 为什么 acoustic 必须 CPU

VITS 架构的 `flow`（仿射耦合）和 `duration`（对数尺度）对 NPU 量化系统性敏感。
三轮验证（Pulsar2 7.0 / AX650 NPU3）：

| 量化方案 | y_lengths 偏差 | mel 余弦 | 渲染 CER |
|---|---|---|---|
| int8（MinMax/Percentile/MSE/KL/BRecQ） | 13-37% | 0.88 | ~0.9（不可懂） |
| U16（激活+权重） | 13% | 0.88 | 0.83 |
| 混合精度 | — | — | 编译失败（AxLayerNorm tiling bug） |
| FP16/F32 | — | — | Pulsar2 7.0 不支持 |

结论：acoustic 必须 CPU fp32（AX650N 实测 0.30s/句）。

## 声码器 NPU 编译（Pulsar2）

### 1. 准备

- Pulsar2 7.0（docker：`docker-registry.aitsw.axera-tech.com/pulsar2:7.0`）
- 校准数据：BigVGAN 输入 100-band mel（`[1,100,512]` 固定，来自模型输出的真实 mel）

### 2. 编译

```bash
export PATH=/opt/pulsar2:$PATH
pulsar2 build --config pulsar2/pulsar2_bigvgan.json
```

配置要点（`pulsar2_bigvgan.json`）：
- `onnx_opt.enable_onnxsim: true` —— 必须开启（BigVGAN 的 edge-pad 节点会导致
  Pulsar2 NPU 后端 AxPad shape 错误，onnxsim 优化后通过）
- 校准方法 `MinMax`/`Percentile` 均可

### 3. 板上运行

```bash
# 板端（AX650N，Ubuntu 22.04）
pip install onnxruntime pypinyin

python infer_board.py --text "你好世界" \
  --acoustic acoustic_female.onnx \
  --vocoder bigvgan_base.axmodel \
  --output out.wav
```

`infer_board.py` 的 `load_vocoder()` 优先 NPU（`AxEngineExecutionProvider`），
也可用 `RemoteAXExecutionProvider`（需板上 18500 daemon）。

## 性能实测（AX650N）

### 时间构成

| 组件 | 耗时 | 说明 |
|---|---|---|
| acoustic CPU | 0.30s | 静态 `max_mel=1024`（单句上限 10.9s），与句子长度几乎无关 |
| vocoder NPU | 0.30s/块 | 每块 512 mel 帧 = 5.46s 音频（约 18x 实时） |
| 后处理 | 0.02s | mel gate + 句尾拉伸，可忽略 |

### RTF

- 短句：0.15-0.19（约 6x 实时）
- 长句（分块）：0.17

### 加速经验

- **动态 shape 在 AX 上反而更慢**（onnxruntime 动态开销，0.71s vs 静态 0.47s）→ 用静态
- **静态 `max_mel` 2048→1024**：acoustic 0.47→0.29s（-39%），质量无损

## 已知限制

- 单句最长约 10.9s（`max_mel=1024`），更长的文本由 `split_sentences()` 自动分句
- BigVGAN 静态 512 帧/块，长 mel 分块 + 交叉淡化拼接（`vocoder_chunked()`）
- NPU int8 vocoder 对个别句子有轻微质量波动（如某些高频细节），本机 fp32 vocoder
  无此问题；如需绝对稳定可把 vocoder 也换 CPU fp32（但 AX 上 >30s/句，不实时）
