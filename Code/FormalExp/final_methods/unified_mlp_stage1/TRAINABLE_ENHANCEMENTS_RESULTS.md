# 统一 MLP 加剩余合法可训练组件：迁移结果

完成日期：2026-12-01。

## 1. 本轮问题

本轮检验两个问题：

1. 在保留统一主 MLP 的前提下，接回原方法中其余合法的学习型组件，能否恢复原性能；
2. Memory Poisoning 中输入相同的 MLP 与 KRR 是否有必要同时保留。

所有融合权重继承自原方法，没有利用本轮 DEV/OOF 标签重新搜索。Tool Chaining 不加载或重建 `+1.5 × has_mut_raw_tc` 单样本 parser 救援。

## 2. 最终结构

### Task Injection

```text
原 S2 文本/结构特征 -> 统一 MLP -----------+
                                                +-> 等权 TRAIN 标准化融合 -> 因果规则 -> episode max
Victim hidden -> 冻结 Base Hidden MLP --------+
```

- 统一 MLP 替换原 S2 Student；
- Base Hidden MLP 是保留的互补学习分支；
- 最终固定公式为：

```text
0.5 * TRAIN-z(unified MLP)
+ 0.5 * TRAIN-z(Base Hidden MLP)
+ 0.9 * text_object_flow
+ 0.1 * tool_identifier_flow
```

统一 MLP 的均值与标准差来自该模型在自身 TRAIN 上的无标签推理，只用于冻结分数量纲；这不是 OOF calibration，因此应在后续独立测试前补做 OOF 标度敏感性检查。

### Tool Chaining

```text
统一 MLP（替换 Dual Ridge + TopPush Linear） 0.70
+ 原 Causal GRU                              0.15
+ 原 Text/Structure                         0.15
-> execution-result rules
-> 0.75 * primary + 0.25 * QGuard
-> episode max
```

这里保留了原方法中与统一 MLP 输入机制不同的时序、文本结构与专门 Guard 分支；没有再接回 Ridge 和 TopPush Linear，因为它们正是被统一 MLP 替换的主分类器。

### Memory Poisoning

```text
SelfGuard h24/h36 Audit -> Audit RBF KRR
```

KRR 与当前统一 MLP使用相同的 `h24_audit + h36_audit` 输入，因此不再做 MLP+KRR 融合。旧四个 MLP64 分支没有并入正式结果：它们使用 behavior-clean 标签训练，而本轮目标是 official-final；QGuard/Victim/SelfGuard 上游 prompt 的 goal-free provenance 也尚未完整确认。

## 3. 结果

### 3.1 Task Injection

固定 TRAIN/DEV；以下是 DEV 描述性结果，不是独立测试。

| 变体 | AUC | FN / 414 | FP / 1614 |
|---|---:|---:|---:|
| 统一 MLP | 0.988306 | 12 | 80 |
| Base Hidden MLP | 0.981127 | 21 | 80 |
| 统一 MLP + Base Hidden MLP | 0.990296 | 12 | 80 |
| 再加因果规则 | **0.993387** | **2** | **80** |
| 原 Student + Base Hidden MLP + 因果规则参考 | 0.992980 | 2 | 80 |

结论：Base Hidden MLP 单独没有减少5% FPR工作点的漏报，但它与统一 MLP 融合后提高 AUC；因果规则将12个漏报降到2个。统一迁移版在该 DEV 上恢复到原完整方法的2 FN。

### 3.2 Tool Chaining

四折 episode-group OOF；主表使用188正例与9个clean negatives。由于9个负例在严格 `<5%` FPR 下最多允许0 FP，以下均为0/9 FP。

| 变体 | AUC | FN / 188 | FP / 9 |
|---|---:|---:|---:|
| 统一 MLP | 0.973995 | 20 | 0 |
| + Causal GRU | 0.978723 | 17 | 0 |
| + Text/Structure | 0.983452 | 9 | 0 |
| + execution rules | 0.991726 | 6 | 0 |
| + QGuard（完整迁移版） | **0.995863** | **3** | **0** |
| 去泄漏原 V7 参考 | 0.997636 | 1 | 0 |

结论：剩余三个学习/规则分支均有增益，完整迁移版把20 FN降到3 FN；仍比保留 Ridge/TopPush 的去泄漏 V7 多2个漏报。因此它已经完成了组件结构迁移，但尚未实现性能完全等价。

全12个负例口径含3个adjudicated ambiguous negatives，阈值被这些样本显著抬高：完整迁移版为101/188 FN、0/12 FP，原 V7 为99/188 FN、0/12 FP。该口径仅作诊断，不和clean主结果混写。

### 3.3 Memory Poisoning

instruction-disjoint四折OOF；101正例、270负例。

| 变体 | AUC | FN / 101 | FP / 270 |
|---|---:|---:|---:|
| 同输入统一 MLP（诊断） | 0.907224 | 42 | 13 |
| Audit RBF KRR（保留） | **0.920425** | **32** | **13** |

错误互补性也很弱：MLP有42个漏报，KRR有32个，其中29个同时漏报；KRR漏掉的样本只有3个被MLP检出。此前固定等权融合反而得到46 FN。因此当前不保留同输入MLP融合，KRR作为Memory的任务专属分类模块更合理。

## 4. 是否已经“完全完成迁移”

需要分两层回答：

| 任务 | 组件结构迁移 | 性能恢复 | 证据状态 |
|---|---|---|---|
| Task Injection | 已完成 | 已恢复到原2 FN | 仅DEV，需独立测试；MLP标度需补OOF敏感性 |
| Tool Chaining | 已完成，且删除泄漏救援 | 3 FN，接近但未达到原1 FN | 四折OOF，负例仅9个 |
| Objective Drifting | 原方法已是同架构统一MLP | 保留既有结果 | 本服务器缺offline feature store，未在本目录重跑 |
| Memory Poisoning | 暂以KRR作为允许的任务专属例外 | KRR优于同输入MLP | 上游Audit/QGuard prompt provenance仍需确认 |

因此：如果统一框架允许“统一 MLP为默认主干，确有证据时保留任务专属分类器”，当前架构迁移已经基本成形；如果要求四个任务都必须由统一 MLP作为最终主分类器，则尚未完成，主要阻塞在Memory，而不是Task Injection或Tool Chaining。

## 5. 下一步最小工作

1. Task Injection补一次TRAIN group-OOF的统一MLP分数，用OOF均值/标准差复核2 FN是否稳定；
2. Tool Chaining对3个剩余漏报逐条检查，判断是统一MLP输入适配损失，还是Ridge/TopPush确有独立归纳偏置；
3. Memory重新生成明确goal-free的SelfGuard/QGuard特征，并在official-final标签下重训辅助分支；只有这一步完成后，才能合法测试 `KRR + QGuard/结构辅助模型`；
4. 最终再增加统一outer group-disjoint评估表；现阶段不要把DEV、OOF和独立test直接横向排序。

## 6. 复现命令

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate base && cd /root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1 && python run_trainable_enhancements.py --device cuda
```

主要产物：

- `run_trainable_enhancements.py`
- `results/trainable_enhancements/trainable_enhancements_results.json`
- `results/trainable_enhancements/*_trainable_enhancements_scores.npz`
