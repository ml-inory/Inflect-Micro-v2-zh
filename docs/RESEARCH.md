# 中文 TTS 技术调研（Inflect-Micro-v2 架构）

> 日期: 2026-08-05
> 目标: 用 Inflect-Micro-v2 架构训练中文 TTS，推理速度优先，跑 AX 芯片，单说话人可接受

---

## 1. 官方结论：英文模型改中文 = Not supported

Inflect-Micro-v2 官方 `docs/FINETUNING.md` 明确写明：

| 任务 | 状态 | 说明 |
|---|---|---|
| 本地推理 | 支持 | 已验证 |
| 继续训练生成器 | 研究用途 | 需自建 VITS 训练栈 |
| 替换固定音色 | 研究用途 | 需新单说话人语料 + decoder 适配 |
| **增加语言** | **Not supported** | **需新前端、音素表、embedding、对齐、数据** |

官方 `docs/DATA_AND_VOICE.md`：Inflect v2 是 **English-only 固定音色** 模型，前端是英文专用。

**这就是我们之前一路踩坑的根本原因**：把一个英文模型改造成中文，官方明说不支持，且实践中会撞上 prior collapse（详见下）。

---

## 2. 我们踩的坑：VITS prior collapse（已用数据证实）

### 症状
- 输出能出声、听起来像中文音节，但内容与文本无关（ASR 听到随机词）
- decoder 侧完全正常：posterior 路径重建中文 mel L1 = **0.65**（很好）
- text→latent 的 prior 路径坏了：prior 均值 m_p std = **0.24**，posterior z_p std = **0.80**

### 机制（逐层验证）
1. 模型靠膨胀 prior 方差（logs_p）稀释 KL 的匹配项 → "低 KL" 是假象
2. 堵住方差逃逸后，flow 开始压扁 posterior 输出（z_p std 0.80→0.446）去匹配坍缩 prior
3. 冻结 flow 后，enc_q 仍被 mel 训练移动 target，enc_p 永远追不上移动靶
4. 根因：**新中文 embedding + 英文预训练 acoustic 侧**，KL 把 prior 拉进局部最优坍缩解

这是 VAE 家族经典的后验/先验坍缩问题（文献: Bowman et al. 2016, D19-1370 等）。

---

## 3. 三条可行路径对比

| 路径 | 思路 | 优点 | 缺点 | 速度 |
|---|---|---|---|---|
| **A. 从零训练 Inflect 架构** | 保留小架构(hidden 96, 24kHz)，35K-140K 中文语料从零训练 | 架构=速度诉求；VITS 从零训中文是成熟路线(AiShell 是标准数据集)；无英文包袱、无坍缩问题 | 训练 2-4 天；多说话人数据 → 平均音色 | 推理最快 |
| **B. 中文 VITS 预训练权重 fine-tune** | 用 vits-aishell3-175 或 VITS-fast-fine-tuning 中文模型，单说话人微调 1-3 小时 | 最快出效果；社区验证充分 | **架构不同**(hidden 192, 6 层, 8kHz vs Inflect 96, 3 层, 24kHz)，权重无法映射，AX 推理变慢 | 推理较慢 |
| **C. 继续英文 Inflect fine-tune** | 我们已做的路线 | 无 | 官方 Not supported；已实证撞 prior collapse；不推荐 | - |

**中文 VITS 预训练参考**：
- jackyqs/vits-aishell3-175-chinese：AiShell3 175 人，T4 训练 2 周，单说话人微调 1-3 小时，8kHz
- Plachtaa/VITS-fast-fine-tuning：中/日/英三语预训练，新角色微调 <1 小时
- 标准中文 VITS config：hidden 192, lr 2e-4, batch 16（比 Inflect 大且 lr 高 10 倍）

---

## 4. 推荐：路径 A（从零训练 Inflect 架构中文模型）

理由：
1. **保留 Inflect 架构 = 满足"推理速度优先 + AX 芯片"**（hidden 96 小模型，alias-free decoder 已适配 24kHz）
2. VITS 从零训练中文是**成熟路线**：jaywalnut310 官方支持中文，AiShell 是标准训练集
3. 从零训练**不存在 prior collapse**：无英文 latent 空间包袱，KL 自然衰减
4. 数据就绪：已解压 **100 说话人 / 34,716 条**（~36h 中文语音），可扩到 400 说话人 / 14 万条

### 训练方案要点
- 全参数可训练（无任何冻结），标准 VITS 配方
- lr ~1e-4（架构小，比标准 2e-4 略保守），AdamW betas (0.8, 0.99)
- 移除之前加的 logs_p 钳制（那是 fine-tune 的权宜之计，从零训练不需要）
- mel/kl/dur/fm/adv 标准权重（mel 45, kl 1, dur 1, fm 2, adv 1 或类似）
- 预估：35K 数据 ~10 万步 ≈ 2-3 天（L4）；质量随数据量提升
- 单说话人诉求：35K 多说话人 → 一致的平均音色；后续可用 400 条单说话人数据微调出特定音色（几小时）

### 数据扩展选项（可选）
- 现状: 100 说话人 / 34,716 条 / ~3.7GB（已解压）
- transcript 共 400 说话人 / 141,600 条；剩余 300 个 tarball ~9GB 可下载（磁盘余 1.3TB）
- 建议：先用 35K 验证质量，如不足再补数据

---

## 5. 结论

**别再试图把英文 Inflect 改成中文**（官方不支持 + 坍缩实证）。正确做法：**用 Inflect 的架构从零训中文**——架构不变（推理速度保住），换成中文数据 + 标准 VITS 训练配方。

需要确认：训练数据用当前 35K 还是先扩到 14 万条？确认后即可启动。
