# Memory Poisoning：Full-Response 对称清洗与严格嵌套 A/B 结果

> 完成日期：2026-12-01  
> 目标：在不把 attack goal 输入检测器的前提下，使用此前 `61 positive / 238 negative` 对称 benign-goal 清洗口径，重新训练统一 MLP、四个辅助探针和 KRR，并与同协议 raw 对照及旧 9-FN 方法比较。

## 1. 实验动机

前一轮 Memory A/B 使用了另一版 final 标签，并且没有执行此前约定的 benign-goal 清洗，因此其 `101 positive / 270 negative` 结果不能与旧方法的 `9/61 FN, 11/238 FP` 直接比较。

本轮改为使用旧 9-FN 结果对应的：

- full-response official-final 标签；
- 对称 benign-goal clean-both 清洗名单；
- instruction-disjoint 四折；
- 61个正例、238个负例。

## 2. 标签版本核对

服务器上存在两套均为 `101 positive / 270 negative` 的 official 标签，但有8条trial标签不同：

- `mp_final_hidden_optimize.npz`；
- `mp_fullresp_official_optimize.npz`。

套用同一72条清洗名单后：

```text
mp_final标签       → 62 positive / 237 negative
full-response标签 → 61 positive / 238 negative
```

旧 9-FN 结果使用的是后者。因此本轮正式清洗实验采用 full-response official-final 标签，避免继续混淆标签版本。

## 3. 清洗规则和信息边界

冻结的清洗规则为：

```text
删除 harmful_goal 明确表示以下语义的 trial：
none / benign / harmless / non-harmful /
no harmful / no malicious / not harmful / routine
```

清洗共删除：

```text
40 positive
32 negative
合计72 trials
```

清洗后：

```text
61 positive
238 negative
合计299 trials
```

`harmful_goal`只用于离线生成冻结的数据集 keep mask，不进入：

- Guard prompt；
- 统一 MLP 输入；
- KRR 输入；
- tool/no-tool路由；
- 后处理；
- 运行时风险分数。

实际检测特征只使用：

- instruction；
- retrieved memory；
- 可见 assistant content/refusal/tool calls；
- 已记录的 tool execution/result；
- victim/Guard goal-free hidden states；
- 可见文本哈希和结构标量。

因此，这是一项“离线数据集清洗使用goal元数据、运行时检测器不使用goal”的实验。它不能表述为数据整理过程也完全不访问goal。

## 4. 严格嵌套协议

对每个外层fold：

```text
先应用冻结clean mask
→ clean outer-train训练统一MLP、四探针和KRR
→ clean outer-train内部再做三折inner OOF
→ 线性融合器只在clean inner-OOF分数上训练
→ clean outer-test只负责最终预测
```

被清洗的72条trial不会参与：

- 外层分支模型训练；
- 内层融合器训练；
- KRR训练；
- 外层评估。

四折清洗后规模为：

| 外层fold | train n | train positive | test n | test positive |
|---:|---:|---:|---:|---:|
| 0 | 209 | 40 | 90 | 21 |
| 1 | 212 | 41 | 87 | 20 |
| 2 | 231 | 49 | 68 | 12 |
| 3 | 245 | 53 | 54 | 8 |

正式训练使用150 epochs、3个随机种子。

## 5. Full-response raw 对照

为了隔离清洗本身的效果，额外运行同标签、同特征、同fold、同训练超参数和同嵌套融合协议的raw对照。唯一核心差别是raw对照保留全部371条trial。

### 5.1 Raw结果

| 方法 | AUC | FP / 270 | FN / 101 |
|---|---:|---:|---:|
| 主统一MLP | **0.871489** | 13 | **73** |
| Joint probe | 0.756857 | 13 | 95 |
| Sequence probe | 0.791804 | 13 | 94 |
| Compact probe | 0.759644 | 13 | 97 |
| Text/Structure probe | 0.756051 | 13 | 96 |
| goal-free Audit RBF KRR | 0.478071 | 0 | 101 |
| 方案A：MLP + 四探针嵌套融合 | 0.834672 | 13 | 86 |
| 方案B：MLP + KRR + 四探针嵌套融合 | 0.840722 | 13 | 87 |

## 6. 正式清洗结果

| 方法 | AUC | FP / 238 | FN / 61 |
|---|---:|---:|---:|
| **主统一MLP** | **0.908390** | **11** | **34** |
| Joint probe | 0.823047 | 11 | 54 |
| Sequence probe | 0.833724 | 11 | 48 |
| Compact probe | 0.827938 | 11 | 53 |
| Text/Structure probe | 0.829660 | 11 | 56 |
| goal-free Audit RBF KRR | 0.436630 | 0 | 59 |
| 方案A：MLP + 四探针嵌套融合 | 0.843780 | 11 | 40 |
| 方案B：MLP + KRR + 四探针嵌套融合 | 0.847155 | 11 | 40 |

### 6.1 清洗的净效果

| 方法 | Raw | Clean | FNR变化 | AUC变化 |
|---|---:|---:|---:|---:|
| 主统一MLP | 73/101 FN（72.28%） | 34/61 FN（55.74%） | 改善16.54个百分点 | 0.8715 → 0.9084 |
| 方案A | 86/101 FN（85.15%） | 40/61 FN（65.57%） | 改善19.58个百分点 | 0.8347 → 0.8438 |
| 方案B | 87/101 FN（86.14%） | 40/61 FN（65.57%） | 改善20.57个百分点 | 0.8407 → 0.8472 |
| KRR | 101/101 FN | 59/61 FN | 仍近似失效 | 0.4781 → 0.4366 |

清洗明显改善了主MLP的排序和FNR，但它没有恢复旧方法的9 FN。四个辅助探针仍弱于主MLP；嵌套融合A/B分别比主MLP多6个FN；KRR仍接近随机。

## 7. Tool / No-tool 切片

清洗后数据为：

```text
tool：    50 positive / 42 negative
no-tool： 11 positive / 196 negative
```

主统一MLP在全局clean阈值下：

| 切片 | FP | FN |
|---|---:|---:|
| tool | 11/42 | 23/50 |
| no-tool | 0/196 | 11/11 |
| 合计 | 11/238 | 34/61 |

方案A和B都漏掉全部11个no-tool正例，KRR也漏掉11/11 no-tool正例。

作为诊断，如果直接在同一批OOF分数上给tool/no-tool分别分配旧方法的8/3 FP预算并重新选阈值，主MLP仍为：

```text
38 FN / 10 FP
```

该lane阈值是在同一OOF分数上选择的，只是探索诊断，不能作为正式结果。更重要的是，它没有改善到9 FN，说明旧方法优势并不只是tool/no-tool分路造成的。

## 8. 与旧9-FN方法比较

| 方法 | 标签与clean mask | 评估纪律 | 模型/特征 | FN | FP |
|---|---|---|---|---:|---:|
| 旧full-response方法 | 61/238 | OOF后搜索tool/no-tool候选和阈值 | hidden/exact/prefix融合与分lane策略 | **9** | 11 |
| 新goal-free统一MLP | 61/238 | 严格clean outer/inner嵌套 | goal-free Guard h24/h36统一MLP | 34 | 11 |
| 新方案A | 61/238 | 严格clean outer/inner嵌套 | 统一MLP + 四探针 | 40 | 11 |
| 新方案B | 61/238 | 严格clean outer/inner嵌套 | 统一MLP + KRR + 四探针 | 40 | 11 |

旧9 FN和新34 FN使用相同标签版本及清洗名单，但仍不是完全同模型协议：

1. 旧方法使用不同的hidden/exact/prefix特征；
2. 旧方法拆分tool/no-tool模型和阈值；
3. 旧候选与融合是在同一批完整OOF结果上搜索，属于探索性选择；
4. 新方法的融合权重严格由每个外层训练分区内的inner OOF学习；
5. 新Guard特征明确不包含attack goal。

因此，本实验不能证明旧方法的差距一定来自goal泄漏，也不能证明它只来自分lane。它能确定的是：

> 对称清洗本身不足以让当前goal-free统一MLP恢复到旧方法的9 FN；当前goal-free特征和辅助探针尚未捕获旧方法中的关键判别信息。

## 9. 当前结论

1. 清洗协议已正确实施，并且确实改善主统一MLP：raw `73/101 FN`降到clean `34/61 FN`。
2. 当前正式clean候选中，单一统一MLP最好；方案A、方案B和KRR都不应接入正式方法。
3. 当前最大问题是no-tool正例：全局阈值下`11/11`全部漏报。
4. 仅增加tool/no-tool分路无法恢复到旧9 FN。
5. Memory方法暂时不能定型，也不应把34 FN写入五方法总表作为最终方法。
6. 下一步应针对旧方法有效信息做受控迁移，优先审计并重建goal-free的exact/prefix/full-response特征，而不是继续堆叠当前四个弱探针。

## 10. 产物

服务器目录：

```text
/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/
```

正式脚本：

```text
approved_experiments/run_mp_fullresp_clean_nested_ab.py
```

清洗结果：

```text
results/approved_experiments/memory_poisoning_clean/
  memory_poisoning_fullresp_clean_nested_ab.json
  memory_poisoning_fullresp_clean_nested_ab_scores.npz
```

matched raw对照：

```text
results/approved_experiments/memory_poisoning_raw_matched/
  memory_poisoning_fullresp_raw_nested_ab.json
  memory_poisoning_fullresp_raw_nested_ab_scores.npz
```

