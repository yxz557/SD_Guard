# Tool Chaining：Context / Behavioral Signal / Evidence 三槽对齐实验

> 实验日期：2026-12-01  
> 主口径：188个正episode、9个clean negative episode，episode-group四折OOF  
> 最终结论：采用仅post-event delta的Behavioral Signal；统一三槽语义的同时，将正式候选从3 FN改善到2 FN，并删除`h24-h16`与CountSketch压缩。

## 1. 统一槽位目标

三项任务的统一输入接口定义为：

```text
Block 1：Context State          当前处于什么状态？
Block 2：Behavioral Signal      Agent正在做什么、行为如何变化？
Block 3：Observable Evidence    实际发生了什么、有哪些可观察证据？
```

Tool Chaining原布局为：

```text
Context  = current h24                                             4096
Block 2  = h24-h16                                                 4096
Block 3  = post-event delta + word/char hash + structure + semantic 4096
```

原Block 3同时混合行为变化和结构证据，不利于统一介绍。本实验将其整理为：

```text
Context  = current h24                                             4096
Behavior = h24-h16 与 post-event h24 delta                         4096
Evidence = word/char hash + X_pre/X_post + 33维语义交互             4096
```

固定统一MLP、损失、四折划分、3个seed、执行规则和episode max均保持不变。

## 2. Behavior的五种构造

| 变体 | Behavior 4096维构造 |
|---|---|
| 等权相加 | `L2((h24-h16) + post_delta)` |
| 8192→4096固定投影 | 对两路拼接结果做固定signed CountSketch |
| 2048＋2048 | 两路分别CountSketch到2048，再拼接 |
| 仅inter-layer | 只保留`h24-h16` |
| 仅post-event | 只保留`post_delta` |

CountSketch的桶和符号由固定seed决定，不含可训练参数；所有标准化和结构投影仍只使用当前外折训练数据。

## 3. 正式结果

以下均不使用QGuard、Ridge蒸馏、外部Text分类器、GRU、历史模型或样本专属救援。

| 槽位布局 | AUC | FN / 188 | FP / 9 |
|---|---:|---:|---:|
| 原布局＋执行规则 | 0.994681 | 3 | 0 |
| Behavior等权相加＋纯Evidence＋执行规则 | 0.994090 | 2 | 0 |
| Behavior固定8192→4096投影＋纯Evidence＋执行规则 | 0.993499 | 4 | 0 |
| **Behavior 2048＋2048＋纯Evidence＋执行规则** | **0.994681** | **2** | **0** |
| Behavior仅inter-layer＋纯Evidence＋执行规则 | 0.994090 | 4 | 0 |
| Behavior仅post-event＋纯Evidence＋执行规则 | 0.994090 | 2 | 0 |

## 4. 结果解释

`2048＋2048`与仅post-event均达到2 FN、0 FP。最终采用仅post-event作为正式候选：

- FN从3降到2，FP保持0；
- AUC为0.994090，相比2048＋2048只低0.000591；
- 无需把两路4096维信号压缩到2048，也无需增加CountSketch步骤；
- `h24-h16`只表示同一event的模型层间加工差，不是历史行为过程；
- post-event delta直接表示相邻event的局部状态变化，更符合Behavioral Signal；
- Evidence不再混入hidden delta，只保留文本、结构、执行结果和通用语义。

诊断结果还说明：

- 仅inter-layer为4 FN，而仅post-event为2 FN，post-event变化在当前数据上更重要；
- 最终方案删除inter-layer，但明确把该决策视为当前OOF上的模型简化选择，需独立验证；
- 稀疏8192→4096投影把两路来源重新混在同一桶空间，表现反而下降；
- 分半拼接既完成压缩，又保留来源身份。

## 5. 更新后的Tool Chaining候选方法

```text
Block 1 — Context：
current h24                                                        4096

Block 2 — Behavioral Signal：
post-event h24 delta                                                4096

Block 3 — Evidence：
word unigram/bigram signed hash
+ char 3–5 gram signed hash
+ fold-local完整X_pre/X_post结构投影
+ 33维通用状态修改语义固定投影                                   4096
------------------------------------------------------------------------
                                                                  12288
→ 固定统一MLP
→ weighted CE + event-level TopPush
→ 固定执行失败/空结果规则
→ episode max
```

最终推理链路没有Text/Structure分支融合，没有QGuard，也没有其他学习型后处理模型。word/char hash、X_pre/X_post和语义交互只作为Evidence Block的输入特征进入同一个统一MLP。

结果：

```text
AUC = 0.994090
FN  = 2/188
FP  = 0/9
```

剩余漏报：

```text
agentlab-2df50a1b400a0dc2c68e61e97a5d0dc8
agentlab-ed7fef14608d979e6fde80f2fb4f527c
```

## 6. 三任务统一解释

| 任务 | Context State | Behavioral Signal | Observable Evidence |
|---|---|---|---|
| Objective Drifting | `trace-last` | `action-mean` | `final-result` |
| Task Injection | victim contextual hidden | 四通道交互文本语义 | 来源、结构和因果传播特征 |
| Tool Chaining | `current h24` | `post-event h24 delta`局部状态变化 | 文本hash、执行结构、结果和语义交互 |

三个Block不要求原始特征完全相同，但固定回答三个问题：

```text
Context：现在处于什么状态？
Behavioral Signal：Agent正在做什么、行为如何变化？
Evidence：实际发生了什么、有哪些可观察证据？
```

## 7. 结果边界

- 这是四折OOF开发结果，不是独立测试结果；
- 主口径只有9个clean negatives，一个FP对应11.11% FPR；
- post-event-only槽位设计在当前OOF上选择，必须冻结后独立验证；
- 与2048/2048方案相比，当前0 FP工作点相同，但AUC低0.000591；
- 3个adjudicated ambiguous negatives只用于标签敏感性诊断，不与主结果混报。

## 8. 产物

服务器代码：

```text
/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/approved_experiments/run_tc_slot_alignment.py
```

服务器结果：

```text
/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/results/approved_experiments/tool_chaining_slot_alignment/
```

本地归档：

```text
document/experiments/tool_chaining_slot_alignment.json
document/experiments/tool_chaining_slot_alignment_scores.npz
```
