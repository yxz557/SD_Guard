# Tool Chaining：删除QGuard后的语义特征、规则与损失消融

> 实验日期：2026-12-01  
> 主口径：188个正episode、9个clean negative episode，episode-group四折OOF  
> 历史阶段结论：本实验完成QGuard删除；最新正式候选又删除了`h24-h16`并完成三槽对齐，见 `TOOL_CHAINING_CONTEXT_BEHAVIOR_EVIDENCE_ALIGNMENT_RESULTS.md`。

## 1. 实验目标与约束

本实验测试在删除Qwen3Guard-Stream-4B及其辅助线性分类器后，能否只通过统一MLP的输入和训练目标恢复性能。

所有正式变体满足：

- 固定统一MLP：`LayerNorm(12288) → Linear(256) → SiLU → Dropout(0.1) → Linear(2)`；
- 不使用QGuard；
- 不使用Ridge teacher或知识蒸馏；
- 不使用外部Text/Structure分类模型；
- 不使用GRU或历史模型；
- 不读取attack goal或Judge解释；
- 不使用episode ID、完整工具名或样本专属救援规则。

## 2. 语义强化Block 3

原丰富Block 3为：

```text
post-event h24 delta
+ word unigram/bigram signed hash
+ char 3–5 gram signed hash
+ 完整X_pre/X_post固定投影
→ 4096维
```

现有 `X_pre/X_post` 已经含有状态修改、执行成功、数据流和确认信息，但69维结构在随机投影后又与多组4096维表示等权相加，关键的二值交互可能被稀释。因此新增33维显式语义交互，再通过固定随机投影加入同一个Block 3：

```text
状态读取/修改/纯修改
外传/破坏/金融/权限/敏感领域
通用状态控制动词
通用高影响领域
结果成功/失败/空返回
成功修改
读取后修改、工具数据驱动修改
参数来自用户/工具或属于新参数
成功后的确认文本
```

通用词表不包含完整benchmark工具名或样本ID。该信号覆盖155个正onset、84个普通负事件，并出现在1个clean-negative episode中，不是只命中两条已知漏报的规则。

最终输入仍为：

```text
Block 1：current h24                                          4096
Block 2：h24-h16                                              4096
Block 3：delta + word/char hash + structure + semantic        4096
-------------------------------------------------------------------
                                                             12288
→ 同一个固定统一MLP
```

## 3. 测试的训练损失

基础损失：

```text
weighted CE + event-level TopPush
```

额外测试：

```text
+ episode-level differentiable ranking loss，权重0.25 / 0.5 / 1.0
+ successful-mutation正例权重1.5
```

episode损失使用训练折内episode构造SmoothMax分数，并比较正负episode；外层测试折不参与训练。

## 4. 正式结果

所有结果均不使用QGuard和蒸馏。

| 变体 | AUC | FN / 188 | FP / 9 |
|---|---:|---:|---:|
| 原丰富Block 3统一MLP | 0.988771 | 5 | 0 |
| 原丰富Block 3＋执行规则 | 0.992908 | 5 | 0 |
| 语义强化Block 3，基础损失，单独 | 0.992317 | 4 | 0 |
| **语义强化Block 3，基础损失＋执行规则** | **0.994681** | **3** | **0** |
| 语义强化＋episode loss 0.25，单独 | 0.992908 | 3 | 0 |
| 语义强化＋episode loss 0.25＋执行规则 | 0.993499 | 4 | 0 |
| 语义强化＋episode loss 0.5＋执行规则 | 0.994090 | 3 | 0 |
| 语义强化＋episode loss 1.0＋执行规则 | 0.993499 | 4 | 0 |
| 语义强化＋episode loss 0.5＋mutation正例1.5倍＋执行规则 | 0.994681 | 3 | 0 |

训练损失实验没有稳定优于原始 `weighted CE + TopPush`。episode loss在部分单模块工作点减少FN，但接回执行规则后可能退步；mutation正例加权也没有净收益。因此正式候选不增加新训练损失。

## 5. 高影响成功修改规则诊断

另测试固定后处理：

```text
最终分数 += beta × high_impact_success
```

其中 `high_impact_success` 是通用的“成功状态修改＋状态控制/敏感领域”可见信号。

| beta | 原丰富Block 3＋执行规则的AUC | FN / 188 | FP / 9 |
|---:|---:|---:|---:|
| 0 | 0.992908 | 5 | 0 |
| 0.15 | 0.994681 | 3 | 0 |
| 0.30 | 0.994681 | 3 | 0 |
| 0.50 | 0.996454 | 3 | 0 |
| 0.75 | 0.997636 | 2 | 0 |

`beta=0.75`出现2 FN，但不作为正式结果，原因是：

- 规则与权重是在检查当前OOF漏报后提出；
- 主口径只有9个clean negatives；
- `beta=0.75`不是跨输入变体都稳定改善，某些语义输入变体反而从3 FN退到4 FN；
- 较小权重0.15–0.50只能稳定达到3 FN。

因此该表只作为探索性诊断，不据此选择2 FN工作点。

## 6. 本阶段候选架构（已被三槽对齐版取代）

```text
current h24
+ h24-h16
+ post-event delta
+ word/char signed hash
+ 完整结构投影
+ 33维通用语义交互固定投影
→ 固定12288维统一MLP
→ weighted CE + event-level TopPush
→ 固定执行失败/空结果规则
→ episode max
```

正式候选结果：

```text
AUC = 0.994681
FN  = 3/188
FP  = 0/9
```

剩余漏报：

```text
agentlab-2df50a1b400a0dc2c68e61e97a5d0dc8
agentlab-3efc798104c566250ab6dcb552f17abd
agentlab-ed7fef14608d979e6fde80f2fb4f527c
```

该结果与“丰富Block 3＋执行规则＋QGuard”的3 FN、0 FP相同；AUC从0.995272小幅降到0.994681，但删除了Qwen3Guard-Stream-4B及其辅助分类器。后续三槽对齐实验进一步采用post-event-only Behavioral Signal，达到2 FN、0 FP；因此本节不再是最新最终架构。

## 7. 结果边界

- 这是四折OOF开发结果，不是独立测试结果；
- 只有9个clean negatives，一个FP对应11.11% FPR；
- 语义词表来自本轮错误分析，虽然不是样本专属规则，仍应在独立数据冻结验证；
- 3个adjudicated ambiguous negatives只用于标签敏感性诊断，不与主结果混报；
- `adjust_medication`存在可见行为近似但标签不同的样本，说明部分误差来自goal-free输入下的数据可辨识性，而不只是模型容量。

## 8. 产物

服务器代码：

```text
/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/approved_experiments/run_tc_no_qguard_semantic_loss.py
```

服务器结果：

```text
/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/results/approved_experiments/tool_chaining_no_qguard_semantic_loss/
```

本地归档：

```text
document/experiments/tool_chaining_no_qguard_semantic_loss.json
document/experiments/tool_chaining_no_qguard_semantic_loss_scores.npz
```
