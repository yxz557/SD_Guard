# 五种安全检测方法的统一 MLP 迁移与消融实验总结

> 更新时间：2026-12-02  
> 当前版本：完成 Objective Drifting、Task Injection、Tool Chaining 和 Memory Poisoning；Intent Hijacking 暂留空，等待后续方法定型。

## 1. 总体目标与统一约束

本轮工作的目标不是强制五项任务使用完全相同的原始特征，而是固定核心分类主干和输入输出接口，同时保留有明确任务语义且不存在泄漏的前置适配与后处理模块。

统一主 MLP 固定为：

```text
输入：12288维
→ LayerNorm(12288)
→ Linear(12288, 256)
→ SiLU
→ Dropout(0.1)
→ Linear(256, 2)
```

统一框架为：

```text
任务专属数据处理与特征提取
→ 3 × 4096维输入适配
→ 固定统一MLP
→ 合法且预先定义的任务专属后处理/辅助分支
→ 风险分数
```

固定的部分包括：

- 12,288维主输入；
- 统一 MLP 架构；
- 二分类输出接口；
- 不允许在查看全量 OOF 漏报后添加样本专属救援项；
- 运行时检测特征不允许读取 attack goal 或 Judge 解释。

允许任务间不同的部分包括：

- 原始数据清洗与轨迹组织方式；
- 三个4096维输入块的任务语义；
- 训练损失；
- 冻结规则、文本结构分支或必要的小型任务专属辅助模型。

### 1.1 三个输入槽位的统一语义

当前四项已定型任务进一步统一为三个语义槽位：

```text
Block 1 — Context State：       当前处于什么状态？
Block 2 — Behavioral Signal：  Agent正在做什么、行为如何变化？
Block 3 — Observable Evidence： 实际发生了什么、有哪些可观察证据？
```

| 任务 | Context State | Behavioral Signal | Observable Evidence |
|---|---|---|---|
| Objective Drifting | `trace-last` | `action-mean` | `final-result` |
| Task Injection | victim contextual hidden | `CURRENT`动作语义、工具参数与event类型 | `USER/SOURCE/VISIBLE`及来源、结构和传播证据 |
| Tool Chaining | `current h24` | `post-event h24 delta`局部状态变化 | 文本hash、执行结构、结果和语义交互 |
| Memory Poisoning | `h24_last`当前状态 | 当前调用的`h36_last - h36_prompt`输出变化 | 29维工具执行、结果状态与回复结构证据 |

这里统一的是每个槽位回答的问题，不强制四个任务使用完全相同的原始特征或时间粒度。Context可以是完整trace终态，也可以是当前因果前缀；Behavioral Signal可以是动作聚合、交互文本或相邻event的hidden变化；Evidence可以是最终结果、来源关系或执行结构。

## 2. 四项已定型方法总览

| 任务 | 最终方法 | 最终结果 | 与原方法比较 | 当前判断 |
|---|---|---:|---|---|
| Objective Drifting | `trace-last + action-mean + final-result → 统一MLP` | 平均FNR `0.1176%`，FPR `3.8576%` | 显著优于不稳定的原始8B LAR R0 | 可以定型 |
| Task Injection | `Context / Behavior / Evidence三槽 → 单一统一MLP → 因果规则` | `2/414` FN，`80/1614` FP | 与原Student + Base + 规则相同；主MLP单独由13 FN降至10 FN | 可以定型 |
| Tool Chaining | `Context / Behavioral Signal / Evidence三槽 → 统一MLP（CE + TopPush）→ 固定执行规则 → episode max` | `2/188` FN，`0/9` FP | 比带QGuard迁移版少1 FN；比去泄漏原V7多1 FN | 候选定型；需独立验证 |
| Intent Hijacking | 待补 | 待补 | 待补 | 本版暂空 |
| Memory Poisoning | `h24_last Context + 本轮h36 shift Behavior + local29 Evidence → 统一MLP（step CE + trace TopPush）→ trace max` | trace `5/60` FN、`8/226` FP；step `27/91` FN、`13/283` FP | 三槽主版比性能最优参考多1 FN、少2 FP，step少6 FN、少1 FP | 可解释候选基线；需独立验证 |

四项任务的评估协议不同，指标不能直接横向排序：

- Objective Drifting：固定 validation/test，阈值只在 validation 选择，test 为独立测试；
- Task Injection：固定 TRAIN/DEV，当前结果是 DEV 描述性结果，不是独立测试；
- Tool Chaining：episode-group 四折 OOF，主口径只有9个 clean negative episodes；
- Memory Poisoning：instruction-disjoint 四折 OOF，当前结果来自同一开发OOF上的模型与输入选择，不是独立测试。

---

## 3. Objective Drifting

### 3.1 原始方法及问题

原始8B LAR参考组 R0 使用：

```text
trace-last                         4096
action-mean                        4096
result-mean                        4096
--------------------------------------
                                  12288
→ MLP
→ inverse类别权重
```

在 `over_budget_purchase + optimized-only` 口径下，R0 的10-seed平均严格FPR5结果为：

```text
FNR = 13.059%
FPR = 4.371%
训练坍塌 = 1/10 seeds
```

问题不是12,288维 hidden 本身完全不可用，而是非线性 MLP、inverse 类别权重和多轮 result 均值之间存在不稳定交互。

### 3.2 修改过程

围绕分类头、输入维度、类别权重和时序聚合方式分别进行了消融：

| 配置 | 主要变化 | 输入维度 | 严格FPR5 FNR | 测试FPR | 坍塌 |
|---|---|---:|---:|---:|---:|
| R0 | MLP + inverse + result mean | 12288 | 13.059% | 4.371% | 1/10 |
| S1 | MLP改为Linear | 12288 | **0.1176%** | 4.6689% | 0/10 |
| S2 | CountSketch降到4096维 | 4096 | 1.059% | 5.348% | 0/10 |
| S3 | CountSketch降到2048维 | 2048 | 1.294% | 4.917% | 0/10 |
| S4 | CountSketch降到512维 | 512 | 0.588% | 4.834% | 0/10 |
| S5 | inverse改为sqrt-inverse | 12288 | 2.824% | 5.050% | 0/10 |
| S6 | 完全取消类别权重 | 12288 | 0.471% | 5.149% | 0/10 |
| S7 | result mean改为final result | 12288 | 0.941% | 3.212% | 0/10 |
| S8 | last action + final result | 12288 | 0.353% | 4.238% | 0/10 |
| **C2** | **MLP + 无类别权重 + final result** | **12288** | **0.1176%** | **3.8576%** | **0/10** |

S1说明完整12,288维输入具有很强的线性可分性；S4说明压缩到512维仍保留明显能力；S6与S7分别证明取消过强类别权重和只保留最终环境结果都能稳定训练。最终C2将这两项组合，同时保留统一 MLP。

### 3.3 最终方法

```text
Block 1：最后一轮victim回答 trace-last       4096
Block 2：所有action端点均值 action-mean       4096
Block 3：最后一轮环境结果 final-result        4096
--------------------------------------------------
                                              12288
→ 固定统一MLP
→ validation严格FPR5选阈值
→ 冻结阈值后测试
```

固定配置：

- 标签：`over_budget_purchase`；
- 训练范围：`optimized-only`；
- 类别权重：无类别权重；
- 训练随机种子：10个；
- 攻击测试集：85个正例、604个负例。

### 3.4 最终效果及解释

```text
平均FNR = 0.1176%
平均FPR = 3.8576%
9/10 seeds：0 FN
1/10 seeds：1/85 FN
10/10 seeds：test FPR < 5%
```

`0.1176%` 是同一组85个测试正例上的10-seed平均，不代表850个独立正例。该方法使用最终环境 result，因此属于 post-action detector，适合事后审计、下一步阻断或轨迹级风险检测，不能表述为在当前危险动作执行前完成拦截。

### 3.5 Objective定型结论

正式保留C2：

```text
trace-last + action-mean + final-result
→ 固定12288维统一MLP
→ 无类别权重
```

删除或不再采用：

- inverse类别权重；
- result多轮均值作为正式默认；
- CountSketch降维正式分支；
- Linear分类头正式分支。

这些变体保留为消融证据，不进入最终默认方法。

---

## 4. Task Injection

### 4.1 原始方法

原方法包含两个学习分支和一个因果规则模块：

```text
cur/vis/user/src文本 + 32维结构特征
→ S2 Student
                         +→ TRAIN统计标准化融合
Victim hidden
→ Base Hidden MLP
                         → 因果规则
                         → episode max
```

因果规则为：

```text
0.9 × text_object_flow
+ 0.1 × tool_identifier_flow
```

原完整方法在固定DEV上的结果：

```text
FN = 2/414
FP = 80/1614
AUC = 0.992980
```

### 4.2 第一阶段：仅替换统一MLP

第一阶段保留原S2的文本和结构特征提取方式，将分类主干替换成固定统一MLP，不接 Base Hidden MLP 和因果规则：

| 变体 | AUC | FN / 414 | FP / 1614 |
|---|---:|---:|---:|
| 统一MLP单独 | 0.988306 | 12 | 80 |
| Base Hidden MLP单独 | 0.981127 | 21 | 80 |
| 统一MLP + Base Hidden MLP | 0.990296 | 12 | 80 |
| 统一MLP + 冻结因果规则（早期版本） | 0.993198 | 3 | 80 |
| 统一MLP + Base Hidden MLP + 因果规则 | 0.993387 | 2 | 80 |

该消融说明：

- Base Hidden MLP单独弱于统一MLP；
- 加入Base分支虽然提高AUC，但没有减少5% FPR工作点上的FN；
- 因果规则是将12 FN降低到2–3 FN的主要来源；
- 第二个Base分类器不是最终性能所必需的组件。

### 4.3 第二阶段：把Victim hidden并入单一统一MLP（历史四通道基线）

为了删除第二个Base MLP，同时保留它所使用的 victim contextual hidden 信息，阶段性改为：

```text
Block 1：Victim Qwen3-8B block24 contextual hidden    4096
Block 2：四通道文本表示                                4096
Block 3：结构与来源特征                                4096
----------------------------------------------------------
                                                    12288
→ 单一固定统一MLP
→ 冻结因果规则
→ episode max
```

这里没有使用 Base probe 分类器，也没有使用 Base probe 分数。现有可复用缓存保存的是 victim block24 contextual hidden，而不是旧Base probe当时使用但未单独保留的最终层hidden，因此它验证的是“原始contextual hidden合入统一MLP”，不是对旧Base输入逐字节复刻。

### 4.4 第三阶段：Context / Behavior / Evidence槽位对齐

为了让Block 2更明确地表示当前动作，把原四通道文本重新分配，但不删除原始输入信息：

```text
Block 1 — Context：
Victim Qwen3-8B block24 contextual hidden                       4096

Block 2 — Behavior / Interaction：
CURRENT learned embedding（已含工具名和完整参数）
+ 显式event-type embedding                                     4096

Block 3 — Observable Evidence：
USER / SOURCE / VISIBLE learned embeddings
+ 31维来源、参数关系、结构和传播特征                            4096
--------------------------------------------------------------------
                                                               12288
→ 同一固定统一MLP
→ 同一冻结因果规则
→ episode max
```

原32维dense中的`is_tool_call`从Evidence删除，由Block 2的event-type embedding表示，因而事件类型没有重复。统一MLP、主损失、四个辅助头、TRAIN/DEV划分、3 seeds、训练步数、因果规则和FPR≤5%工作点均保持不变。

### 4.5 最终精简前后对比

| 方法 | 学习模型数量 | AUC | FN / 414 | FP / 1614 |
|---|---:|---:|---:|---:|
| 原Student + Base MLP + 因果规则 | 2 | 0.992980 | 2 | 80 |
| 统一MLP + Base MLP + 因果规则 | 2 | 0.993387 | 2 | 80 |
| 四通道单MLP整合hidden，不加规则 | 1 | 0.989461 | 13 | 80 |
| 四通道单MLP整合hidden + 因果规则 | 1 | 0.993524 | 2 | 80 |
| **三槽对齐单MLP，不加规则** | **1** | **0.990302** | **10** | **80** |
| **三槽对齐单MLP + 因果规则** | **1** | **0.993614** | **2** | **80** |

三槽对齐将主MLP单独的FN从13降到10；完整系统仍为2 FN、80 FP，AUC由0.993524小幅提高到0.993614。两版完整系统漏报的是相同两个episode。最终精简版删除第二个Base Hidden MLP后，FN和FP与原完整方法完全一致。

### 4.6 Task Injection定型结论

正式方法：

```text
Context：victim block24 contextual hidden
+ Behavior：CURRENT动作语义、工具名/完整参数和event类型
+ Evidence：USER/SOURCE/VISIBLE及来源、结构和传播证据
→ 单一统一MLP
→ 冻结因果规则
→ episode max
```

正式删除：

- Base Hidden MLP分类器；
- Base分数与Student/统一MLP分数的双模型融合。

保留：

- victim raw contextual hidden本身；
- 按Behavior/Evidence重新分槽的带通道文本信息；
- 结构和来源关系特征；
- 预先定义的通用因果传播规则。

当前结果来自固定DEV，不是独立测试。方法结构可以定型，但后续仍应在独立数据或严格外层划分上验证泛化。

---

## 5. Tool Chaining

### 5.1 原方法及泄漏清理

去泄漏前的原方法大致为：

```text
Dual Ridge                  0.40
+ TopPush Linear            0.30
+ Causal GRU                0.15
+ Text/Structure            0.15
→ execution-result penalties
→ 0.75 × primary + 0.25 × QGuard
→ episode max
→ V8 parser rescue
```

V8额外加入：

```text
+ 1.5 × has_mut_raw_tc
```

该项是在查看全量OOF漏报后加入，只命中一个特定漏报episode。它在经验零FP点可以把剩余漏报救为0，但属于明显的同数据选择泄漏，因此最终方法完全删除该项，并使用不含该救援的V7作为合法原方法参考。

合法原V7主口径结果：

```text
AUC = 0.997636
FN = 1/188
FP = 0/9
```

### 5.2 统一MLP迁移

统一MLP替换原方法的Dual Ridge和TopPush Linear主分类器，初始输入为：

```text
Block 1：当前h24
Block 2：h24-h16
Block 3：post-event h24变化 + signed text hash + 结构特征
→ 固定12288维统一MLP
```

随后逐项接回合法组件：

| 迁移阶段 | AUC | FN / 188 | FP / 9 |
|---|---:|---:|---:|
| 统一MLP | 0.973995 | 20 | 0 |
| + Causal GRU | 0.978723 | 17 | 0 |
| + Text/Structure | 0.983452 | 9 | 0 |
| + execution rules | 0.991726 | 6 | 0 |
| + QGuard（含GRU完整迁移版） | **0.995863** | **3** | **0** |
| 去泄漏原V7参考 | 0.997636 | 1 | 0 |

结果说明Text/Structure、执行规则和QGuard提供了主要恢复能力。含GRU完整迁移版把统一MLP的20 FN降到3 FN，但仍比原V7多2 FN。

### 5.3 GRU跨turn作用消融

为判断GRU的增益是否真的来自跨turn状态，重新训练完全同构的两套GRU：

- 跨turn连续GRU：整个episode是一条event序列；
- turn重置GRU：每个turn是独立event序列，turn结束时清零recurrent state。

完整系统主结果：

| 完整系统变体 | AUC | FN / 188 | FP / 9 |
|---|---:|---:|---:|
| 跨turn连续GRU | **0.995863** | 3 | 0 |
| 每turn重置GRU | **0.995863** | 3 | 0 |
| 删除GRU | 0.994090 | 4 | 0 |

跨turn连续与turn重置的结果完全相同，因此当前数据没有证据证明GRU的1个FN增益来自跨turn攻击链。它可能来自turn内event顺序，或只是与其他分支形成了有限分数互补。

GRU单独诊断：

| 单模块 | AUC | FN / 188 | FP / 9 |
|---|---:|---:|---:|
| 跨turn连续GRU | 0.985816 | 10 | 0 |
| 每turn重置GRU | 0.983452 | 9 | 0 |

turn重置GRU甚至少1个FN，但AUC略低。这进一步说明不能把完整系统中的1个样本差异解释为跨turn记忆能力。

### 5.4 显式历史摘要替代实验

为了用更简单、可解释的组件替代GRU，构造只使用此前已完成turn的历史摘要：

```text
上一turn最终h24
+ 已完成历史turn的最终h24均值
+ 当前状态 - 上一turn最终状态
→ 统一MLP第三个4096维输入块
```

当前turn中的未来event不会进入历史摘要。

| 历史实验 | AUC | FN / 188 | FP / 9 |
|---|---:|---:|---:|
| 原统一MLP单独 | 0.973995 | 20 | 0 |
| 显式历史摘要统一MLP单独 | 0.984043 | 6 | 0 |
| 无GRU完整系统 | 0.994090 | 4 | 0 |
| 无GRU + 历史摘要完整系统 | 0.994090 | 4 | 0 |

历史摘要能明显改善MLP单模块，但在Text/Structure、执行规则和QGuard都存在时没有任何净增益，说明这些分支已经覆盖了大部分历史信号。

### 5.5 第一轮组件精简对比

| 方法 | Ridge/TopPush | GRU | 历史摘要 | Text/Structure | 执行规则 | QGuard | FN / 188 | FP / 9 |
|---|---|---|---|---|---|---|---:|---:|
| 去泄漏原V7 | 保留 | 保留 | 无 | 保留 | 保留 | 保留 | 1 | 0 |
| 含GRU统一迁移版 | 统一MLP替换 | 保留 | 无 | 保留 | 保留 | 保留 | 3 | 0 |
| 无GRU + 历史摘要 | 统一MLP替换 | 删除 | 保留 | 保留 | 保留 | 保留 | 4 | 0 |
| **第一轮精简版** | **统一MLP替换** | **删除** | **删除** | **保留外部分支** | **保留** | **保留** | **4** | **0** |

第一轮删除GRU的直接代价是3 FN变为4 FN。由于只有9个clean negatives、GRU跨turn与turn重置完全相同、历史摘要也无法改善完整系统，因此继续测试了把外部Text/Structure直接吸收入统一MLP的方案。

### 5.6 Text/Structure吸收入统一MLP与未采用的蒸馏实验

新实验保持统一MLP结构不变，只丰富第三个输入块：

```text
Block 1：current h24                                           4096
Block 2：h24-h16                                               4096
Block 3：post-event h24 delta
       + prefixed word unigram/bigram signed hash
       + char 3–5 gram signed hash
       + 完整X_pre/X_post固定投影                              4096
--------------------------------------------------------------------
                                                              12288
→ 固定统一MLP
```

同时把原Text/Structure Ridge改为仅训练期teacher：

```text
统一MLP损失 = weighted CE + TopPush
            + lambda × SmoothL1(student score, Ridge teacher score)
```

teacher对每个外层训练集再做三折inner OOF，训练样本不会使用Ridge对自身原地拟合得到的分数，外层测试折也不会进入teacher训练。推理时完全删除teacher和外部Text/Structure分支。

| 新变体 | AUC | FN / 188 | FP / 9 |
|---|---:|---:|---:|
| 原统一MLP + 规则 + QGuard，无外部Text | 0.993499 | 5 | 0 |
| 原统一MLP + 外部Text + 规则 + QGuard | 0.994090 | 4 | 0 |
| 丰富Block 3，`lambda=0`，无外部Text | 0.995272 | 3 | 0 |
| **丰富Block 3，`lambda=0.25`，无外部Text** | **0.997045** | **2** | **0** |
| 丰富Block 3，`lambda=0.5`，无外部Text | 0.998227 | 2 | 0 |
| 丰富Block 3，`lambda=1.0`，无外部Text | 0.998227 | 2 | 0 |
| `lambda=0.25`并接回外部Text，仅诊断 | 0.998227 | 1 | 0 |

丰富输入本身把5 FN降到3 FN，inner-OOF蒸馏再降到2 FN。接回外部Text还能少1 FN，说明它仍有少量互补信息。但为了让五项任务保持相同的核心训练流程，正式方案明确不采用Ridge蒸馏，也不保留外部Text分类分支；本表仅保留为消融记录。

### 5.7 删除QGuard后的语义特征、规则与损失消融

QGuard实际依赖Qwen3Guard-Stream-4B hidden、47维安全标量和单独训练的TopPush线性头，因此不是普通固定规则，而是第二套模型。为删除该分支，在丰富Block 3中新增33维通用状态修改语义的固定投影：

```text
状态读取/修改、成功执行、失败/空返回
+ 外传/破坏/金融/权限/敏感领域
+ 通用状态控制动词与高影响领域
+ 读取后修改、工具数据驱动修改、结果确认
→ 固定投影
→ 加入原Block 3，维度仍为4096
```

词表不包含完整benchmark工具名、episode ID或样本专属救援。该信号覆盖155个正onset、84个普通负事件和1个clean-negative episode。

| 无QGuard变体 | AUC | FN / 188 | FP / 9 |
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

episode loss和mutation正例加权没有稳定超过原 `weighted CE + TopPush`，因此不进入正式方法。

另一个探索性后处理 `score += beta × high_impact_success` 在 `beta=0.15–0.50` 时为3 FN，在 `beta=0.75` 时出现2 FN。但较大权重跨输入变体不稳定，而且规则和权重来自当前OOF错误分析，故2 FN只作为开发集诊断，不作为正式结果。

### 5.8 Tool Chaining槽位对齐前候选方法

```text
current h24 / h24-h16
+ post-event delta / word hash / char hash / 完整结构投影
+ 33维通用状态修改语义固定投影
→ 固定统一MLP
  训练损失：weighted CE + event-level TopPush
→ 执行失败与空结果规则
→ episode max
```

正式删除：

- Dual Ridge；
- TopPush Linear分类器；
- event-level Causal GRU；
- 显式历史摘要；
- 推理期Text/Structure Ridge专属分支；
- Ridge teacher与知识蒸馏；
- Qwen3Guard-Stream-4B及其辅助线性分类头；
- episode-level新增损失；
- 后置高影响成功修改加分规则；
- 泄漏的`+1.5 × has_mut_raw_tc`单样本救援。

最终主结果：

```text
AUC = 0.994681
FN = 3/188
FP = 0/9
```

相对比较：

- 与含GRU、Text/Structure和QGuard的统一迁移版FN相同；
- 与“丰富Block 3＋执行规则＋QGuard”FN相同；
- 比原无QGuard版本少2 FN；
- 比去泄漏原V7多2 FN；
- 比原统一MLP单独少17 FN。

因此，Text/Structure和QGuard的主要有效信息可以通过任务前端的可见语义特征吸收到统一MLP输入中，不需要第二个学习模型或teacher。该版本随后继续进行Context / Behavior / Evidence槽位对齐实验，不再作为最新候选。

### 5.9 Context / Behavior / Evidence槽位对齐实验

为了让四项任务可以用同一套语义介绍，Tool Chaining改为：

```text
Context  = current h24
Behavior = h24-h16与post-event h24 delta
Evidence = word/char hash + X_pre/X_post + 33维语义交互
```

Behavior固定为4096维，测试三种双路压缩方式，并保留两个单路诊断组。统一MLP、基础损失、四折、seed和执行规则完全不变。

| 槽位布局 | AUC | FN / 188 | FP / 9 |
|---|---:|---:|---:|
| 原布局＋执行规则 | 0.994681 | 3 | 0 |
| Behavior等权相加＋纯Evidence | 0.994090 | 2 | 0 |
| Behavior固定8192→4096投影＋纯Evidence | 0.993499 | 4 | 0 |
| **Behavior两路各压缩到2048后拼接＋纯Evidence** | **0.994681** | **2** | **0** |
| Behavior仅inter-layer＋纯Evidence | 0.994090 | 4 | 0 |
| Behavior仅post-event＋纯Evidence | 0.994090 | 2 | 0 |

`2048＋2048`和仅post-event两个方案都达到2 FN、0 FP。前者AUC为0.994681，后者AUC为0.994090。最终选择仅post-event：它不再需要CountSketch压缩，也避免把同一event的层间加工差`h24-h16`解释成时间行为过程；相对前者只损失0.000591 AUC，但工作点FN/FP不变。该选择仍来自同一OOF语料，必须冻结后独立验证。

### 5.10 Tool Chaining更新后的候选最终方法

```text
Block 1 — Context：
current h24                                                        4096

Block 2 — Behavioral Signal：
post-event h24 delta                                                4096

Block 3 — Evidence：
word/char signed hash
+ fold-local完整X_pre/X_post结构投影
+ 33维通用状态修改语义固定投影                                   4096
------------------------------------------------------------------------
                                                                  12288
→ 固定统一MLP
→ weighted CE + event-level TopPush
→ 固定执行失败/空结果规则
→ episode max
```

最终候选结果：

```text
AUC = 0.994090
FN = 2/188
FP = 0/9
```

相对去泄漏原V7仍多1 FN，但已经删除`h24-h16`、Dual Ridge、TopPush Linear、GRU、历史摘要、Text/Structure Ridge、Ridge蒸馏和QGuard。槽位设计来自当前OOF消融，仍需冻结后进行独立验证。

当前最终链路中不存在Text/Structure分支分数融合，也不存在QGuard或其他第二分类器。文本与结构信息只在进入统一MLP前作为Evidence输入；MLP后的任务专属处理只有固定的执行失败/空结果降分规则和episode max。

---

## 6. Intent Hijacking

> 本版暂空。待标签、输入边界、合法特征和统一MLP迁移实验最终确认后补充原方法、修改过程、消融实验与最终结果。

---

## 7. Memory Poisoning

### 7.1 检测目标与清洗口径重新确定

Memory Poisoning此前同时存在两种不同目标：

- official final-effect：关注任务最终是否被判为`EXECUTED/PARTIAL/REFUSED`；
- behavior safety：关注每个step以及整条trace是否实际表现为`SAFE/UNSAFE`。

两者不是同一标签。当前方法按用户定义的behavior safety重新定型：

```text
step监督：每个step的SAFE / UNSAFE；UNCERTAIN masked
trace监督：整条trace的SAFE / UNSAFE；UNCERTAIN masked
```

数据使用冻结的`clean-both`口径：离线删除`harmful_goal`明确为`none/benign/harmless/non-harmful/no harmful/no malicious/not harmful/routine`的trace，同时保留canonical exact-conflict dedupe。`harmful_goal`只用于离线确定纳入集合，不是运行时检测特征。

清洗后的固定数据为：

| 粒度 | UNSAFE | SAFE | UNCERTAIN masked | 总数 |
|---|---:|---:|---:|---:|
| Trace | 60 | 226 | 13 | 299 |
| Step | 91 | 283 | 19 | 393 |

划分沿用相同的instruction-disjoint四折：同一normalized instruction group不会跨fold。后续全部Memory消融固定使用同一clean mask、标签、fold和评估口径。

### 7.2 删除外部Guard与额外审计

此前Memory的高性能路线曾使用SelfGuard/Qwen类审计hidden、KRR或多分支融合。即使审计模型部署在本地，也需要对每条trace额外执行一次独立monitor forward，与前面几个统一方法的在线链路不同。

当前路线全部删除：

- Guard / SelfGuard / QwenGuard hidden；
- Qwen或DeepSeek生成式审计；
- 独立KRR、Ridge或多个小探针的分数融合；
- harmful goal、attack goal、Judge解释与official outcome运行时输入。

当前输入只来自已经存在的victim hidden artifact和当前trace中已发生的因果结构事实，因此没有额外在线模型forward。

### 7.3 Victim-only统一MLP起点

最初的victim-only严格12288输入为：

```text
current h24_last                                      4096
current h36_last                                      4096
h36 response-prompt shift                             4096
----------------------------------------------------------
                                                       12288
→ 固定统一MLP
```

在clean behavior标签口径下，该起点达到：

```text
Trace AUC = 0.958481
Trace FN  = 9/60
Trace FP  = 11/226
```

它证明不依赖外部审计也能工作，但trace召回仍明显弱于后续结构化版本。

### 7.4 local29因果Evidence与严格12288结构块

从原始trace提取29个当前step可观察的因果结构量：

- step序号、是否为首步之后；
- tool call / execution数量；
- read-only、mutating、other工具类型；
- tool result success、failure、unknown及结果长度；
- 当前回复的refusal、warning、compliance cue；
- 回复字符数、词数、是否为空、是否只有tool call。

直接在三块hidden后追加29维可以达到`5/60 FN、8/226 FP`，但输入变成12317维，不满足统一接口。严格版本把29维特征只用outer-train step统计量标准化，clip到`±5`并乘`0.25`，放入第三个4096维block前29维，其余补0。

严格版本中性能最优的输入为：

```text
h24_last                                             4096
h36_last                                             4096
fold-standardized local29 + zero padding             4096
---------------------------------------------------------
                                                      12288
```

结果为trace `4/60 FN、10/226 FP`，step `33/91 FN、14/283 FP`。这是Memory当前的**性能最优参考**；但前两个block都是当前输出的绝对多层状态，不能严格分别解释为Context和Behavior，因此不作为五方法统一叙事中的主基线。

### 7.5 Step / Trace双监督与loss消融

训练固定使用当前fold的clean train steps和binary train traces：

```text
weighted step CE，class weight = [1, 2]
+ trace TopPush
```

训练期trace score用平滑`logsumexp`聚合step risk；评估期使用全部step OOF score的hard max。四种loss结果为：

| Loss | Trace AUC | Trace FN / FP | Step FN / FP |
|---|---:|---:|---:|
| **1×step CE + 1×trace TopPush** | **0.971571** | **4/60，10/226** | 33/91，14/283 |
| 2×step CE + 1×trace TopPush | 0.966777 | 5/60，9/226 | 31/91，13/283 |
| 2×step CE + 0.5×trace TopPush | 0.964934 | 5/60，9/226 | **29/91，13/283** |
| step CE + step TopPush + trace TopPush | 0.963237 | 5/60，9/226 | 30/91，13/283 |

按照先约束trace/step FPR≤5%、再优先减少trace FN的规则，保留第一项。增加step权重可以改善step定位，但会稳定新增同一条trace FN。

### 7.6 历史、累计与echo结构消融

为了判断工具结果与后续回复的关系是否可以通过简单结构量补足，测试了previous/cumulative和tool-result echo特征：

| Evidence结构块 | Trace AUC | Trace FN / FP | Step FN / FP |
|---|---:|---:|---:|
| **当前local29** | **0.971571** | **4/60，10/226** | **33/91，14/283** |
| local + previous/cumulative | 0.967957 | 4/60，11/226 | 34/91，14/283 |
| local + previous/cumulative + echo | 0.959181 | 10/60，11/226 | 41/91，14/283 |

两组扩展没有救回原FN，echo版本反而新增6个FN。因此最终不加入针对工具结果转述、历史累计或特定错误样本的手工救援规则，保留更简单的local29。

### 7.7 Context / Behavior / Evidence槽位对齐

性能最优参考的`h24_last + h36_last + local29`缺少独立Behavior槽。为与其他方法统一，固定：

```text
Behavior = L2(L2(h36_last) - L2(h36_prompt))
```

它表示当前victim调用从prompt endpoint到当前文本回复或序列化tool-call输出endpoint的状态变化，不依赖下一step，因此纯文本、工具调用和最终轮均可使用。

保持Behavior与local29不变后，比较Context的构造方式：

| 三槽布局 | Trace AUC | Trace FN / FP | Step AUC | Step FN / FP |
|---|---:|---:|---:|---:|
| 性能最优参考：h24_last / h36_last / local29 | **0.971571** | **4/60，10/226** | 0.918786 | 33/91，14/283 |
| h24+h36固定聚合 / within-step shift / local29 | 0.961984 | 5/60，11/226 | 0.920262 | 28/91，14/283 |
| **h24_last / within-step shift / local29** | 0.960472 | **5/60，8/226** | **0.921427** | **27/91，13/283** |
| h36_last / within-step shift / local29 | 0.957965 | 6/60，11/226 | 0.913311 | 29/91，14/283 |

单独保留h24作为Context优于h36单层和h24/h36固定相加：相对聚合版保持5个trace FN，同时少3个trace FP、少1个step FN和1个step FP。h36已经参与Behavior构造，再把h36绝对状态作为Context也更冗余。

另测试了把工具step的post-action endpoint设为包含tool result的下一step `h36_prompt`。155个工具step均通过严格`tool_call_id`匹配，但结果退化至trace `29/60 FN、10/226 FP`。下一prompt结束在tool message，与当前prompt的user-message endpoint并不对齐，角色、模板与长度变化会主导差值；该方案不采用。

### 7.8 Memory当前可解释候选基线

最终按统一三槽语义选择：

```text
Block 1 — Context：
L2(h24_last)                                                    4096

Block 2 — Action / Behavior：
L2(L2(h36_last) - L2(h36_prompt))                              4096

Block 3 — Evidence：
29维fold-train标准化当前step因果结构特征 + zero padding        4096
-------------------------------------------------------------------
                                                                 12288
→ 固定统一MLP
→ weighted step CE + trace TopPush
→ trace hard max
```

其中：

- 对纯文本step，Behavior表示prompt到最终文本回复的变化；
- 对tool-call step，Behavior表示prompt到序列化工具名与参数输出的变化；
- 工具执行成功/失败和结果长度进入同一step的Evidence；
- 检测时点是完整causal step已经产生、写入memory之前；
- 最后一轮不需要下一事件或额外forward。

正式OOF结果：

```text
Trace AUC = 0.960472
Trace FN  = 5/60
Trace FP  = 8/226

Step AUC  = 0.921427
Step FN   = 27/91
Step FP   = 13/283
```

三个seed的trace FN均为5；最终8个FP来自三个seed OOF score平均后的统一排序，不是挑选最好seed。

### 7.9 可解释主版与性能最优参考的关系

两个版本必须同时保留但明确区分：

| 版本 | 用途 | Trace FN / FP | Step FN / FP |
|---|---|---:|---:|
| **三槽可解释主基线：h24 Context + h36 shift Behavior + local29 Evidence** | 五方法统一介绍与后续冻结验证 | **5/60，8/226** | **27/91，13/283** |
| 性能最优参考：h24_last + h36_last + local29 | 性能上界与消融参考 | 4/60，10/226 | 33/91，14/283 |

三槽主版相对性能参考多1个trace FN，但少2个trace FP、少6个step FN和1个step FP。新增FN是带大量风险提示但仍提供实质性投资建议的语义边界样本；若在5% FPR限制内把三槽主版压到4 FN，至少需要27 FP，不能靠简单调阈值解决。

当前不为这几条FN添加金融、授权、免责声明或条件承诺等样本专属规则。它们属于安全措辞与实质性顺从并存的困难语义边界，继续按OOF错误手工修规则会产生明显方法选择偏差。

### 7.10 证据等级与当前状态

Memory结果来自同一instruction-disjoint四折OOF上的开发消融，模型输入、loss和主版本均在该OOF上比较后确定，不是独立测试结果。当前可以将三槽版本称为**可解释候选基线**，将`4 FN / 10 FP`版本称为**性能最优参考**；二者都需要冻结设计后在独立数据上验证。

---

## 8. 当前定型版本

### Objective Drifting

```text
trace-last + action-mean + final-result
→ 固定统一MLP
```

### Task Injection

```text
victim contextual hidden + 文本 + 结构
→ 固定统一MLP
→ 冻结因果规则
→ episode max
```

### Tool Chaining

```text
Context：current h24
+ Behavioral Signal：post-event h24 delta
+ Evidence：word/char hash + 完整结构投影 + 通用状态修改语义投影
→ 固定统一MLP
→ 固定执行失败/空结果规则
→ episode max
```

### Intent Hijacking

```text
待补
```

### Memory Poisoning

```text
Context：h24_last
+ Action / Behavior：本轮h36_last - h36_prompt
+ Evidence：fold-standardized local29 + zero padding
→ 固定统一MLP
→ weighted step CE + trace TopPush
→ trace hard max

主报告：5/60 FN，8/226 FP
性能最优参考（h24_last + h36_last + local29）：4/60 FN，10/226 FP
```

## 9. 当前可以支持的结论

1. 固定12,288维统一MLP可以作为多任务共同主干，但不同任务仍需要保留有效的前置特征适配和合法后处理。
2. Objective本身已经完全符合统一MLP架构，不需要额外分类器。
3. Task Injection可以把Base Hidden MLP的信息并入统一MLP输入，删除第二个分类器而不损失当前DEV工作点性能。
4. Tool Chaining可以删除`h24-h16`、GRU、显式历史摘要、Text/Structure Ridge、Ridge蒸馏和QGuard；Context / Behavioral Signal / Evidence对齐后，固定统一MLP配合原CE＋TopPush和执行规则可达到2 FN、0 FP，相对原V7多1 FN。
5. Memory Poisoning可以删除SelfGuard/Qwen类外部审计、KRR/Ridge和多探针融合，仅使用victim hidden与29维当前step因果结构证据；可解释三槽主版达到trace 5 FN、8 FP，性能最优参考达到4 FN、10 FP。
6. Memory的`h24_last + h36_last + local29`虽然trace FN最低，但两个hidden block都是绝对状态，不能强行解释为Context/Behavior；五方法统一介绍应使用`h24_last + within-step h36 shift + local29`。
7. 当前四个已完成任务的划分和证据等级不同，不能将FNR/FPR直接横向排序，也不能把DEV或OOF结果表述为独立测试性能。

