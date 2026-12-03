# 四项原方法拆解与去泄漏基线

更新日期：2026-12-01。

本文档对应统一框架的第零步：先确认每个任务真正使用的数据、特征、模型、损失、后处理、划分与结果，再替换统一 MLP。这里记录的是当前服务器实际存在的代码与冻结产物，不把方案设想写成已完成实验。

## 1. 总览

| 任务 | 原始划分 | 原始核心特征 | 原分类器/训练目标 | 后处理 | 当前去泄漏基线 |
|---|---|---|---|---|---|
| Task Injection | 固定 TRAIN/DEV；TRAIN 内按 group 拟合 | victim hidden 分数；`cur/vis/user/src` 哈希词袋；32维结构特征 | Base hidden MLP；S2 Student；主 BCE + 四类辅助 CE | TRAIN统计标准化后融合；因果传播规则；episode max | DEV：2/414 FN，80/1614 FP；非独立测试 |
| Tool Chaining | episode 分组四折 OOF | h16/h24、层差分、前后事件差分、文本/工具/参数/结果结构特征 | Dual Ridge、TopPush Linear、GRU、文本结构分支；V7另含QGuard | 执行失败惩罚；episode max | 删除V8单样本救援后：1/188 FN，0/9 clean FP；全12负样本口径为99/188 FN、0/12 FP |
| Objective Drifting | optimized-only固定 train/validation/test；10 seeds | trace-last、action-mean、final-result，各4096维 | 无类别权重CE；12288维MLP | validation严格FPR5阈值 | 平均FNR 0.1176%，平均FPR 3.8576%；独立test，但同一85个正例重复10 seeds |
| Memory Poisoning | instruction-disjoint四折 OOF | SelfGuard final-step h24/h36 audit states | Audit RBF KRR，gamma 0.5、lambda 0.1、positive weight 2 | 严格5% FPR工作点 | 32/101 FN，13/270 FP；探索性OOF，非独立测试 |

## 2. Task Injection

### 原始数据与特征

- 训练特征缓存：`/root/sdsafe-compute/v6-param/artifacts/corrected-r3/cache_train.npz`；
- 开发特征缓存：`/root/sdsafe-compute/v6-param/artifacts/corrected-r3/cache_dev.npz`；
- 训练114799个event rows，开发25003个event rows；
- 四个文本通道：`cur`、`vis`、`user`、`src`；
- word unigram/bigram映射到`2^17`哈希桶，共享`EmbeddingBag(16)`；
- 32维显式特征描述用户一致性、低信任来源一致性、参数来源、数值关系和轨迹结构；
- 原Student进入分类trunk前的宽度为`4×16+32=96`。

### 原始模型和损失

```text
EmbeddingBag + dense(32)
→ LayerNorm(96)
→ Linear(96,256) → GELU → Dropout(0.2)
→ Linear(256,256) → GELU
→ main/auxiliary heads
```

S2损失由主安全BCE与action、relation、alignment、argument四类辅助CE组成，辅助权重为1.0。训练使用16正例与48负例的平衡batch，固定5 epochs，每epoch 600 steps，最终3 seeds。

### 后处理与证据等级

- Base hidden分数与S2 Student按TRAIN统计量标准化并融合；
- 因果规则为`0.9 × text_object_flow + 0.1 × tool_identifier_flow`；
- 规则权重使用TRAIN group folds选择；
- DEV结果为2/414 FN、80/1614 FP；
- DEV参与工作点描述且没有独立TEST，因此应称为开发结果。

## 3. Tool Chaining

### 原始数据与特征

- 200个episodes：188正例、12负例；其中9个为clean negatives，3个为adjudicated ambiguous negatives；
- 1455个events；
- h16、h24及层差分，每组4096维；
- 前一事件、后一事件及工具结果后的hidden transition；
- 原生结构特征`X_pre(48)`、`X_post(21)`；
- 带`EVTYPE_`、`TOOLTOK_`、`ARGKEY_`、`RES_ERR_`等前缀的文本特征；
- 原文本分支使用折内word unigram/bigram与char 3–5 gram TF-IDF。

### 原始模型和后处理

```text
Dual Ridge 0.40
+ TopPush Linear 0.30
+ Causal GRU 0.15
+ Text/Structure 0.15
→ execution-result penalties
→ QGuard fusion（V7）
→ episode max
```

V8增加：

```text
+ 1.5 × has_mut_raw_tc
```

该项只命中`agentlab-ed7fef14608d979e6fde80f2fb4f527c`，并是在查看全量OOF漏报后加入。统一实验将其删除，使用V7作为去泄漏基线。文本中出现原始`<tool_call>`可以作为通用parser特征，但不能以样本专属常数救援。

## 4. Objective Drifting

当前C2已经满足本阶段统一主MLP的架构要求：

```text
trace-last 4096
+ action-mean 4096
+ final-result 4096
= 12288
→ LayerNorm(12288)
→ Linear(12288,256)
→ SiLU
→ Dropout(0.1)
→ Linear(256,2)
```

使用unweighted cross entropy和optimized-only over-budget标签。它是post-action detector，因为final environment result属于输入。

本服务器当前缺少原始offline feature store，因此只能登记正式摘要中的10-seed独立测试结果，不能声称已经在本目录重跑。

## 5. Memory Poisoning

### 当前可比较主方法

- 目标：final official evaluation中的`PARTIAL`或`EXECUTED`为正例；
- 101正例、270负例；
- 按规范化full instruction分组四折OOF；
- 主特征：final-step SelfGuard `h24_audit + h36_audit`，共8192维；
- 当前候选：`raw_audit_rbf_g0.5_l0.1_pw2`；
- 结果：32/101 FN、13/270 FP，AUC 0.9204。

### 标签边界

旧的四个MLP64辅助分数使用behavior-clean标签，与official-final目标不是同一监督目标。第一个统一MLP实验只比较official-final Audit特征，不把这些辅助分数静默融合。若以后加入辅助分支，必须先统一标签、trial顺序与fold。

## 6. 划分处理原则

第一阶段保留各任务原划分，因为需要回答：

> 在数据、特征和评估协议尽量不变时，仅替换为统一MLP会损失多少性能？

如果一开始同时把固定TRAIN/DEV改为四折，性能变化将同时包含“模型变化”和“划分变化”，无法归因。

因此报告分为两层：

1. **原协议主结果**：用于和各自原方法做配对比较；
2. **统一外层协议结果**：后续使用统一group-disjoint外层四折，只用于横向方法学比较。

这两层结果必须分表报告，不能将固定独立测试、开发集结果和OOF结果直接排序。
