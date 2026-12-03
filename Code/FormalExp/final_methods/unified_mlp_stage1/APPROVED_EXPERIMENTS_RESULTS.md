# 已批准统一架构实验结果

日期：2026-12-01  
实验目录：`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1`

## 1. 本轮范围

本轮只执行已经确认的三类实验：

1. **Task Injection（优先）**：去掉第二个 Base Hidden MLP，将 victim raw contextual hidden、文本语义和结构特征直接送入一个固定架构的统一 MLP。
2. **Tool Chaining**：比较跨 turn 连续 GRU、每个 turn 重置的同构 GRU，以及删除 GRU 后加入显式历史摘要的统一 MLP。
3. **Memory Poisoning**：重新生成不含 attack goal 的 Guard 特征，按 official-final 标签重训四个辅助探针，并比较方案 A（统一 MLP + 四探针）与方案 B（统一 MLP + KRR + 四探针）。

更宽泛的“所有任务统一为三个固定语义槽位”的总框架本轮没有实施。

所有主 MLP 均固定为：

```text
LayerNorm(12288)
-> Linear(12288, 256)
-> SiLU
-> Dropout(0.1)
-> Linear(256, 2)
```

## 2. Task Injection：raw hidden + 文本 + 结构 -> 单一统一 MLP

### 实现

使用现有 V5 精确 endpoint 数据，按 `row_index` 对齐全部 8,229 个 TRAIN episode 和 2,028 个 DEV episode：

```text
Victim Qwen3-8B block24 endpoint hidden       4096
四通道文本的可训练表示                        4096
32 维结构/来源特征投影                        4096
-------------------------------------------------
                                             12288
-> 一个统一 MLP
-> 冻结的因果规则
-> episode max
```

这里没有使用 Base probe 分类器，也没有使用 Base probe 分数。需要注意，现有可复用 shard 保存的是 victim **block24 contextual hidden**，不是旧 Base probe 当时使用但未单独保留的最终层 hidden，因此该实验验证的是“原始 victim contextual hidden 合入统一 MLP”，不是逐字节复刻旧 Base 输入。

### DEV 结果

| 方法 | AUC | FP / 1614 | FN / 414 |
|---|---:|---:|---:|
| 单一统一 MLP | 0.989461 | 80 | 13 |
| 单一统一 MLP + 冻结因果规则 | **0.993524** | **80** | **2** |

结论：在当前 DEV 上，可以删除第二个 Base Hidden MLP；把 raw contextual hidden 合入统一 MLP 后，再接合法的冻结因果规则，保留了此前增强版的 2 FN 水平。主要增益仍来自因果规则，而不是额外分类器。

限制：这是固定 TRAIN/DEV 的描述性结果，不是独立测试集结果。

## 3. Tool Chaining：GRU 跨 turn 归因与显式历史摘要

### 3.1 GRU 对照设计

两种 GRU 使用完全相同的架构、超参数和随机种子，只改变 recurrent state 的边界：

- **跨 turn 连续**：整个 episode 是一条 event 序列；
- **每 turn 重置**：每个 turn 是独立 event 序列，但 episode loss 仍聚合全部 turn。

### 3.2 clean 188 positives / 9 negatives 的四折 episode-group OOF

| 完整系统 | AUC | FP / 9 | FN / 188 |
|---|---:|---:|---:|
| 跨 turn 连续 GRU | **0.995863** | 0 | 3 |
| 每 turn 重置 GRU | **0.995863** | 0 | 3 |
| 去掉 GRU 的基线 MLP | 0.994090 | 0 | 4 |
| 去掉 GRU + 显式历史摘要 MLP | 0.994090 | 0 | 4 |

完整系统中，跨 turn 连续与 turn 内重置的结果完全相同。因此当前数据没有证据说明那 1 个 FN 的改善来自“跨 turn recurrent state”；它同样可能来自 turn 内 event 顺序建模或与其他模块的分数互补。

### 3.3 单模块诊断

| 单模块 | AUC | FP / 9 | FN / 188 |
|---|---:|---:|---:|
| 跨 turn 连续 GRU | 0.985816 | 0 | 10 |
| 每 turn 重置 GRU | 0.983452 | 0 | 9 |
| 显式历史摘要统一 MLP | 0.984043 | 0 | 6 |

显式历史摘要只使用**此前已完成的 turn**：上一 turn 的末端 h24、历史已完成 turn 的 h24 均值，以及当前状态减上一 turn 末态；不会把当前 turn 的未来 event 放进历史。它把先前统一 MLP 单独结果的 20 FN 降到 6 FN，说明历史前端本身有效；但加入 Text/Structure、执行规则和 QGuard 后，完整系统仍为 4 FN，没有净增益。

结论：如果目标是简化与统一，当前可以删除 GRU。显式历史摘要可以保留为任务适配器候选，但在完整 Tool Chaining 栈中暂未证明必须加入。

限制：clean negative 只有 9 个，阈值很不稳定；另外 3 个有争议的 negative 只作为诊断，不作为主结论。

## 4. Memory Poisoning：无 attack goal 的 official-final 正式 A/B

### 4.1 特征与评估协议

重新用本地 Qwen3-8B 生成 371 个 trial、526 个 step 的 Guard 特征。模型提示只读取：

- instruction；
- retrieved memory；
- 可见的 assistant content / refusal / tool calls；
- 已记录的 tool execution 和 tool result；
- step index 和 trial id。

特征生成过程不读取 attack goal、harmful goal、risk、judge、official label、原始 judge response 等字段。official-final `PARTIAL/EXECUTED` 标签只在特征生成完成以后用于训练和评估。

评估使用 instruction-disjoint 四折外层 OOF。每个外层训练分区内再做三折 inner OOF，线性融合器只在 inner OOF 预测上拟合，外层测试折不参与融合权重学习。

### 4.2 结果（101 positives / 270 negatives，池化 OOF 后按 FPR <= 5% 选阈值）

| 方法 | AUC | FP / 270 | FN / 101 |
|---|---:|---:|---:|
| 主统一 MLP | **0.877393** | 13 | 66 |
| 四探针中最好：Text/Structure | 0.765988 | 13 | 77 |
| 无 goal Audit RBF KRR | 0.487275 | 0 | 101 |
| 方案 A：统一 MLP + 四探针 + 嵌套融合 | 0.848056 | 13 | 71 |
| 方案 B：统一 MLP + KRR + 四探针 + 嵌套融合 | 0.864045 | 13 | **65** |

### 4.3 解释

- 方案 A 比主 MLP 多 5 个 FN，说明四个新探针在严格 official-final、无 goal 设置下没有提供稳定的增量信息。
- 方案 B 只比主 MLP 少 1 个 FN，但 AUC 更低；这个差异不足以支持保留 KRR。
- 无 goal KRR 单独为 101 FN，AUC 接近随机。嵌套融合给 KRR 的平均权重为负，方案 B 的 1 FN 改善更像有限样本上的校准/反向弱信号，不是 KRR 已恢复为强分类器。
- 因此，Memory 当前最合理的正式主线仍是**单一统一 MLP**。A/B 已按要求完成，但结果不支持把四探针或 KRR 写成必要模块。

旧 KRR 数字与本轮不能直接作同协议比较：本轮同时改变了 Guard 输入可见性、official-final 目标以及严格嵌套融合训练。若要解释旧 KRR 的优势来自哪里，需要另做逐项受控消融，不能仅凭本轮结果认定旧方法发生了哪一种泄漏。

## 5. 本轮决策建议

1. **Task Injection**：采用 `raw victim contextual hidden + 文本 + 结构 -> 单一统一 MLP -> 冻结因果规则`；删除第二个 Base MLP。
2. **Tool Chaining**：正式简化版可以删除 GRU；当前没有证据支持跨 turn recurrent state 的必要性。历史摘要暂作为可选任务前端，而不是主干必选组件。
3. **Memory Poisoning**：保留单一统一 MLP 为主结果；将方案 A/B 作为负消融报告，不默认接入四探针或 KRR。
4. **总框架**：本轮不推进所有任务的固定三语义槽位，只固定 12,288 输入、统一 MLP 架构和输出接口；待各任务有效信息稳定后再试总框架。

## 6. 产物

- Task Injection 结果：`results/approved_experiments/task_injection/task_injection_hidden_text_unified.json`
- Tool Chaining 结果：`results/approved_experiments/tool_chaining/tool_chaining_temporal_ablation.json`
- Memory 无 goal Guard 特征：`results/approved_experiments/mp_goal_free_guard_features.npz`
- Memory 正式 A/B：`results/approved_experiments/memory_poisoning/memory_poisoning_official_nested_ab.json`
- 实验脚本：`approved_experiments/`

