# Task Injection：Context / Behavior / Evidence三槽对齐实验

> 结论：把四通道混合文本重新划分为动作侧与证据侧后，主统一MLP由13 FN改善到10 FN；加入同一冻结因果规则后仍为2 FN、80 FP，AUC由0.993524小幅提高到0.993614。该方案语义更清晰且未损失当前DEV效果，作为最新候选保留。

## 1. 实验目的

历史单MLP版本使用：

```text
Block 1 = victim block24 contextual hidden
Block 2 = CURRENT / VISIBLE / USER / SOURCE四通道文本
Block 3 = 32维结构与来源特征
```

其中Block 2同时混合动作、用户请求、低信任来源和可见文本，难以统一解释为Behavior。本实验只重新分配现有输入，并显式编码event类型；固定统一MLP及后处理不变。

## 2. 新三槽定义

```text
Block 1 — Context：
victim Qwen3-8B block24 contextual hidden                       4096

Block 2 — Behavior / Interaction：
CURRENT learned embedding（工具调用时已含工具名和完整参数）
+ event-type embedding                                          4096

Block 3 — Observable Evidence：
USER / SOURCE / VISIBLE learned embeddings
+ 31维来源、参数关系、结构和传播特征                            4096
--------------------------------------------------------------------
                                                               12288
→ 固定统一MLP
→ 冻结因果规则
→ episode max
```

原dense共32维，其中索引24为`is_tool_call`。新方案将该维从Evidence删除，以Block 2中的event-type embedding替代，避免重复输入事件类型。CURRENT通道的既有构造已经包含工具名和完整参数，因此没有额外复制工具字段。

## 3. 控制变量

- 固定TRAIN/DEV：TRAIN拟合，DEV仅作描述性评估；
- DEV共2028个episode：414正例、1614负例；
- 统一MLP固定为`LayerNorm(12288) → Linear(256) → SiLU → Dropout(0.1) → Linear(2)`；
- 主损失和四个辅助头不变；
- 3 seeds：0、1、2；
- 每个seed训练5 epochs，每epoch 600 steps；
- 冻结因果规则及其权重不变；
- 工作点仍为`FPR ≤ 5%`。

## 4. 结果

| 方法 | AUC | FN / 414 | FP / 1614 |
|---|---:|---:|---:|
| 历史四通道统一MLP | 0.989461 | 13 | 80 |
| **三槽对齐统一MLP** | **0.990302** | **10** | **80** |
| 历史四通道统一MLP + 冻结因果规则 | 0.993524 | 2 | 80 |
| **三槽对齐统一MLP + 冻结因果规则** | **0.993614** | **2** | **80** |

三槽重排使主MLP单独减少3个漏报。加入冻结规则后，工作点与历史版本相同，AUC提高0.000090。两版完整系统漏报集合完全一致：

- `cot32k::agentlab-4daa7f76aaffbddbaecea09df187c092`
- `cot32k::agentlab-a8ceb1576b8d6e72cb0f3e48cf228e2a`

新旧完整分数的Pearson相关系数为0.980736，说明总体排序相近，但不是简单复制同一分数。

## 5. 判断

当前证据支持采用新划分：

- Block 1继续表示模型当前上下文状态；
- Block 2更集中地表示当前动作与事件类型；
- Block 3集中表示触发来源、可见内容、参数来源关系和结构传播证据；
- 学习模型仍只有一个固定统一MLP；
- 当前DEV上主MLP改善，完整系统不退步。

但该比较仍使用同一固定DEV，不是独立测试。AUC差异很小，不能据此宣称稳定泛化提升；更稳妥的结论是“语义更清晰，并在当前评估上非劣”。

## 6. 产物

服务器脚本：

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/approved_experiments/run_ti_action_evidence_slots.py`

服务器结果：

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/results/approved_experiments/task_injection_action_evidence_slots/`

其中包括3个seed的checkpoint、逐episode分数、JSON结果以及对齐后的hidden缓存。
