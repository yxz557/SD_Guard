# 统一 MLP 第一阶段结果

完成日期：2026-12-01。

## 1. 结论摘要

第零步的去泄漏基线和第一组“原始特征提取器 + 统一MLP，不带性能增强型后处理”均已完成。统一主MLP固定为：

```text
LayerNorm(12288)
→ Linear(12288,256)
→ SiLU
→ Dropout(0.1)
→ Linear(256,2)
```

结果表明：固定MLP能够作为共同主干运行，但目前不能直接替代所有原方法。Task Injection基本复现了规则前基础阶段；Tool Chaining和Memory Poisoning出现明显性能下降，说明专门模型和后处理确实提供了重要能力。

## 2. 配对结果

| 任务 | 原协议 | 去泄漏原方法 | 统一MLP-only | 变化 | 解释 |
|---|---|---:|---:|---:|---|
| Task Injection | 固定TRAIN/DEV | 完整规则版：2/414 FN，80/1614 FP | 12/414 FN，80/1614 FP | +10 FN | 与原base fusion的12 FN相同；差距主要来自因果规则后处理 |
| Tool Chaining | episode-group四折OOF，9 clean negatives | V7：1/188 FN，0/9 FP | 20/188 FN，0/9 FP | +19 FN | 单一MLP未保住Ridge、TopPush、GRU、文本分支和QGuard的互补性 |
| Objective Drifting | 固定train/validation/test，10 seeds | C2平均FNR 0.1176%，FPR 3.8576% | 同一现有C2 | 无新替换 | C2本身就是固定的12288维统一MLP；本机缺offline features，未重跑 |
| Memory Poisoning | instruction-group四折OOF | Audit RBF KRR：32/101 FN，13/270 FP | 42/101 FN，13/270 FP | +10 FN | 在同一Audit hidden view上，RBF KRR当前优于固定MLP |

## 3. 详细结果

### 3.1 Task Injection

统一MLP保留：

- `cur/vis/user/src`四通道；
- `2^17 × 16`共享EmbeddingBag；
- 32维结构特征及TRAIN统计标准化；
- action、relation、alignment、argument四类辅助CE；
- 原固定TRAIN/DEV协议和三种子训练。

统一MLP不使用：

- Base hidden MLP分数融合；
- 因果传播规则；
- 其他专属后处理。

结果：

```text
AUC 0.9883
FN 12/414 = 2.8986%
FP 80/1614 = 4.9566%
```

冻结原方法的base fusion同样是12 FN、80 FP，完整因果规则版为2 FN、80 FP。因此下一步将冻结的通用因果规则接到统一MLP后是合理实验，但必须单独报告MLP-only与MLP+rule。

### 3.2 Tool Chaining

统一MLP适配器使用：

```text
block 1: current h24
block 2: h24-h16
block 3: post-event h24 delta + signed text hash + fold-train-standardized structure
```

训练使用weighted cross entropy和TopPush；评估采用原四折episode OOF及episode max。没有读取或使用V8的`has_mut_raw_tc`。

clean-negative口径：

```text
AUC 0.9740
FN 20/188 = 10.6383%
FP 0/9 = 0%
```

作为标签敏感性诊断，如果把3个adjudicated ambiguous negatives也纳入零误报阈值，则为109/188 FN、0/12 FP。该数字不能与9-negative主口径混报，也说明负样本定义和数量对结果影响很大。

### 3.3 Objective Drifting

C2已经使用完全相同的主MLP与12288维输入，因此不需要进行“分类器替换”。正式摘要的10-seed平均结果为：

```text
FNR 0.1176%
FPR 3.8576%
```

但10个seed测试的是同一组85个正例，不等于850个独立正例。本服务器缺少离线特征库，本次只登记既有结果，没有生成伪复现输出。

### 3.4 Memory Poisoning

为了保持标签一致，本次只比较official-final目标下的Audit特征：

```text
SelfGuard final-step h24_audit 4096
+ SelfGuard final-step h36_audit 4096
+ zero padding 4096
= 12288
```

统一MLP使用positive-weight-2 cross entropy与TopPush。结果：

```text
AUC 0.9072
FN 42/101 = 41.5842%
FP 13/270 = 4.8148%
```

原Audit RBF KRR为AUC 0.9204、32 FN、13 FP。因此核模型不能简单解释成一种loss；如果目标是保持性能，更合理的做法是允许KRR作为后置专门模块，并报告它相对MLP-only的独立增益。

## 4. 如何处理不同评估划分

当前不应强行只保留一种划分。第一轮保留原协议是正确的，因为它控制了数据划分变量，使结果能够回答：

> 只替换主分类器后，性能改变了多少？

证据等级如下：

| 任务 | 当前证据 | 是否独立测试 |
|---|---|---|
| Task Injection | 固定DEV上的开发结果 | 否 |
| Tool Chaining | 四折OOF开发结果 | 否 |
| Objective Drifting | 固定独立TEST，10 seeds | 是 |
| Memory Poisoning | 四折OOF探索结果 | 否 |

后续可以补统一外层group-disjoint四折，但它应作为第二张表，不能替换本次配对比较，也不能和Objective独立测试直接排序。

## 5. 下一步建议

下一阶段建议实现第三组：

```text
原始特征提取器
→ 统一MLP
→ 合法且预先冻结的任务专属后处理
```

具体为：

1. Task Injection：接回通用因果传播规则；
2. Tool Chaining：逐项接回执行失败判断、GRU、文本分支和QGuard，但继续删除单样本`+1.5`救援；
3. Memory Poisoning：将Audit RBF KRR作为显式专门模块，先统一标签再考虑四个辅助MLP；
4. 每项继续同时报告MLP-only和MLP+post-module，防止后处理掩盖MLP本身的能力。

本阶段已经说明：统一框架可以采用“固定主MLP + 任务前置适配器 + 合法后置模块”，但不适合要求固定MLP单独取代所有原有专门模型。
