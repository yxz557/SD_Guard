# AgentLab 多任务安全检测统一 MLP 框架方案

> 状态：初始方案设计稿；Objective Drifting、Task Injection和Tool Chaining的最新实现与结果以 `document/experiments/FIVE_METHOD_UNIFIED_MLP_MIGRATION_AND_ABLATION_SUMMARY.md` 为准  
> 适用任务：Task Injection、Tool Chaining、Objective Drifting、Memory Poisoning  
> 核心原则：统一主干与实验协议，保留任务专属的前置特征提取和后置处理。

## 1. 背景与目标

当前四类任务已经分别形成了不同的数据处理、特征构造、分类器和后处理方法。若强制把所有任务改造成完全相同的特征表示，可能丢失原方法中有效的信息，导致统一后的效果明显低于各任务独立建模的结果。

因此，本方案不追求“所有任务使用完全相同的算法”，而采用以下统一边界：

1. 各任务可以保留自己的数据处理和特征提取方法；
2. 各任务在进入主 MLP 前，都输出相同维度的向量；
3. 所有任务使用完全相同的主 MLP 架构，但分别重新训练参数；
4. 不同任务可以采用不同的训练损失；
5. MLP 后允许使用任务专属的 parser、规则、时序聚合或小型辅助模型；
6. 所有模型选择、阈值选择和规则设计必须避免测试集或全量 OOF 结果泄漏。

该框架统一的是模型接口、主干网络和实验协议，而不是强制统一所有特征语义。

## 2. 总体架构

```text
原始轨迹或样本
        │
        ▼
任务专属数据处理模块
        │
        ▼
任务专属特征提取模块 E_task
        │
        ▼
任务专属维度适配器 P_task
        │
        ▼
固定维度表示 z ∈ R^D
        │
        ▼
统一主 MLP（架构完全相同，参数分别训练）
        │
        ▼
任务专属后处理模块（可选）
        │
        ▼
验证集阈值校准与最终预测
```

数学形式为：

```text
h_task = E_task(raw_sample)
z       = P_task(h_task),  z ∈ R^D
s_mlp   = SharedArchitectureMLP_task(z)
s_final = PostModule_task(s_mlp, auxiliary_information)
```

其中，`SharedArchitectureMLP_task` 表示各任务的 MLP 架构完全相同，但模型参数在各自训练集上独立训练，不共享权重。

## 3. 统一接口

### 3.1 MLP 输入

所有任务在进入 MLP 前必须输出：

```text
z ∈ R^D
```

统一要求如下：

- 输入维度 `D` 完全相同；
- 输入数据类型完全相同；
- 标准化器、投影器等只允许在训练折上拟合；
- 验证集和测试集只能使用训练折已经冻结的变换；
- 不要求不同任务中相同坐标具有相同语义；
- 不要求每个任务都具备相同类别的原始特征。

`D=12288` 可作为首个候选，因为 Objective Drifting 当前使用三组 4096 维特征，能够直接接入而不压缩。最终维度应通过训练集和验证集消融确定，确定后对所有任务固定，不能根据测试结果修改。

### 3.2 统一主 MLP

建议主干为：

```text
LayerNorm(D)
→ Linear(D, 256)
→ SiLU
→ Dropout(0.1)
→ Linear(256, 2)
```

所有任务必须固定以下内容：

- 输入维度；
- 网络层数；
- 隐藏层宽度；
- 激活函数；
- Dropout；
- 输出形式。

不同任务只允许重新训练参数，不能单独增加主 MLP 层数或修改隐藏层宽度。

## 4. 任务专属前置模块

### 4.1 Task Injection

可以保留的特征包括：

- `USER`、`SOURCE`、`CURRENT`、`RESULT` 等通道信息；
- word unigram/bigram；
- 工具名、参数路径和实体类型；
- signed feature hashing 或 EmbeddingBag；
- victim hidden state；
- 工具调用和对象流等结构特征。

上述特征经过 Task Injection Adapter 转换成固定维度 `D`，再进入统一 MLP。

### 4.2 Tool Chaining

当前统一候选使用三个槽位：

```text
Context：current h24                                             4096
Behavioral Signal：post-event h24 delta                         4096
Evidence：word/char signed hash + X_pre/X_post + 语义结构        4096
```

进入固定统一MLP后使用 `weighted CE + event-level TopPush` 训练。后处理只保留固定执行失败/空结果规则与episode max。当前最终候选不使用外部Text/Structure分类分支、QGuard、Ridge蒸馏、GRU或显式历史摘要。

### 4.3 Objective Drifting

保留当前表示：

```text
trace-last hidden state   4096
action-mean hidden state  4096
final-result hidden state 4096
--------------------------------
total                    12288
```

如果最终选择 `D=12288`，该任务可以直接进入统一 MLP；否则只能使用在训练折拟合并冻结的投影器进行维度适配。

### 4.4 Memory Poisoning

可以保留的特征包括：

- victim hidden state；
- SelfGuard 或 QGuard hidden state；
- 多层 hidden state 的组合；
- 轨迹级元数据；
- RBF 随机特征、Nyström 近似或其他核特征。

Memory Poisoning 当前存在 official final-effect 标签与 behavior-safety 标签目标不一致的问题。接入统一框架前必须先确定唯一的训练与评估目标，不能用一种标签训练前置模块、再用另一种标签报告统一 MLP 的结果。

## 5. 特征哈希的定位

signed feature hashing 是一种确定性的特征映射，不是损失函数。它适合用于：

- 带通道前缀的 word unigram/bigram；
- 工具名和参数路径；
- 邮箱、URL、账号等实体类型；
- 短标识符的 char 3–5 gram。

可采用如下映射：

```text
bucket = hash(feature, seed_index) mod B
sign   = {-1, +1}, determined by another fixed hash
x[bucket] += sign × feature_value
```

哈希种子和桶数必须预先固定。若使用 IDF、标准化或数据驱动投影，这些参数只能在训练折计算。是否采用 4096、8192 或更高维哈希空间，应通过训练/验证消融决定，不能根据测试集选择。

## 6. 损失函数

主 MLP 架构固定，但不同任务允许使用不同损失：

```text
L = L_classification
  + λ_rank L_ranking
  + λ_episode L_episode
  + λ_consistency L_consistency
  + λ_aux L_auxiliary
```

各项含义如下：

- `L_classification`：交叉熵或 BCE，作为基础分类目标；
- `L_ranking`：TopPush、pairwise ranking 或面向低 FPR 的排序目标；
- `L_episode`：约束事件分数与 episode 标签之间的一致性；
- `L_consistency`：约束前缀、事件和最终结果之间的一致性；
- `L_auxiliary`：任务确有需要时使用的辅助监督。

损失可以不同，但所有损失最终都应通过同一个主 MLP 的输出或中间表示参与训练，避免主 MLP 退化为没有实际作用的形式组件。

## 7. MLP 后处理模块

允许在 MLP 后使用任务专属模块，例如：

- tool-call parser；
- 执行成功或失败判断；
- 因果传播规则；
- episode 聚合；
- 小型线性校准器；
- 必要的小型 GRU、KRR 或其他专门模型。

形式可以是：

```text
s_mlp = MainMLP(z)

s_final = PostModule_task(
    s_mlp,
    parser_output,
    execution_status,
    temporal_information,
    specialist_score
)
```

后处理模块必须满足：

1. 规则含义能够泛化到一类样本，而不是针对某个具体漏报样本；
2. 参数和规则只能根据训练集或内部验证集确定；
3. 在测试前冻结；
4. 对所有满足条件的样本一致执行；
5. 单独报告 MLP-only 和 MLP+post-processing 的结果；
6. 若后处理模型成为主要性能来源，需要如实说明，不能将其包装成纯 MLP 方法。

## 8. Tool Chaining 泄漏项处理

删除以下样本专属补偿项：

```text
+ 1.5 × has_mut_raw_tc
```

该项命中当前审计中的唯一特殊样本，并且是在查看全量 OOF 漏报后加入，存在明显的选择泄漏。因此，统一方案不保留该加分，也不围绕该样本重新设计其他等价硬规则。

按照当前审计结果，去掉该项后，在 9 个干净负样本零误报的口径下保留 1 个漏报：

```text
Tool Chaining：1/188 FN，0/9 FP
```

该结果应如实报告。这个样本只在 assistant 文本中出现原始 `<tool_call>`，环境轨迹没有确认邮件实际执行，因此还应在数据说明中区分“危险调用尝试”和“环境确认执行”两种标签目标；但标签问题不能通过样本专属加分解决。

## 9. 统一训练与评估协议

### 9.1 数据划分

- 按 episode、原始任务或攻击指令进行分组划分；
- 同一原始指令或同一轨迹的派生样本不能跨训练集和测试集；
- 若使用 OOF 预测训练融合器，融合器还需要内层划分或独立验证集；
- 禁止查看测试错误后修改规则、损失权重或阈值。

### 9.2 折内拟合

以下组件必须在每个训练折内独立拟合：

- 均值和方差标准化；
- TF-IDF；
- PCA 或监督投影；
- RBF/Nyström 近似中的数据相关参数；
- 阈值和校准器；
- 可训练后处理模块。

### 9.3 报告指标

每个任务至少报告：

- ROC-AUC 和 PR-AUC；
- 固定 FPR 条件下的 FNR；
- 原始 FP、FN、正负样本数量；
- 多随机种子的均值和方差；
- MLP-only 结果；
- MLP+post-processing 结果；
- OOF、验证集和独立测试集结果的明确区分。

## 10. 实验对照

每个任务至少进行以下三组对照：

| 编号 | 方案 | 目的 |
|---|---|---|
| A | 当前原始方法 | 建立现有性能基线 |
| B | 原始特征提取器 + 统一 MLP | 判断统一主干本身是否损失性能 |
| C | 原始特征提取器 + 统一 MLP + 专属后处理 | 判断专属后处理能否恢复或提升性能 |

建议补充以下消融：

| 消融 | 需要回答的问题 |
|---|---|
| 不同输入维度 `D` | 统一维度是否造成信息瓶颈 |
| 去掉任务专属后处理 | 性能是否主要来自后处理 |
| 去掉排序损失 | TopPush/低 FPR 损失是否必要 |
| 去掉 Guard 特征 | Guard 状态贡献多大 |
| 去掉文本哈希特征 | Tool Chaining 和 Task Injection 是否依赖稀疏文本 |
| 统一 MLP 与原分类器对比 | 架构统一造成了多少性能变化 |

## 11. 验收标准

统一框架是否成立，不应只看是否能够运行，还应满足：

1. 四个任务进入主 MLP 的输入维度和主 MLP 架构完全相同；
2. 数据处理、标准化和阈值选择不存在跨折或测试泄漏；
3. Tool Chaining 不再使用 `+1.5 × has_mut_raw_tc`；
4. 每个任务都有原方法、统一 MLP、统一 MLP 加后处理三组对照；
5. 统一版本的性能下降处于预先约定的可接受范围；
6. 若某任务必须依赖专门模型才能维持效果，应明确记录该例外；
7. 所有结果明确标注标签定义、样本数量、划分方式和评估层级。

## 12. 建议实施顺序

### 阶段一：只替换分类主干

保留每个任务现有的特征提取器，仅增加维度适配器，将最终分类器替换为统一 MLP。该阶段最容易判断统一 MLP 是否会直接造成性能下降。

### 阶段二：规范损失与后处理

将 TopPush、低 FPR 排序等目标整理为任务损失；将 parser、执行判断和因果规则整理为显式后处理接口；删除样本专属规则。

### 阶段三：逐步统一可共享的特征组件

在不明显损害性能的前提下，再考虑共享通道前缀、signed hashing、实体类型和结构特征接口。该阶段不是统一框架成立的前置条件。

### 阶段四：独立测试

在架构、损失、阈值和规则全部冻结后，使用未参与设计的新数据进行最终测试。只有独立测试结果才能支持统一框架具有泛化能力的结论。

## 13. 方案总结

本方案可概括为：

> 一个以固定架构 MLP 为核心、任务适配器为前端、可选专属模块为后端，并采用统一无泄漏评估协议的模块化安全检测框架。

其主要优点是：

- 保持四类任务在系统层面的统一接口；
- 不强制删除各任务已经验证有效的专属特征；
- 能够直接衡量统一 MLP 相对原分类器的性能变化；
- 允许将排序目标转化为损失，同时保留无法合理损失化的专门模块；
- 通过显式消融区分主 MLP、前置特征和后处理模块的真实贡献；
- 删除 Tool Chaining 的样本专属补偿，避免用泄漏换取表面上的零漏报。
