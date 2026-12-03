# Tool Chaining：Text/Structure 吸收入统一 MLP 的实验结果

> 实验日期：2026-12-01  
> 主评估口径：188 个正 episode、9 个 clean negative episode，episode-group 四折 OOF  
> 历史消融结论：该方案有效，但最终统一架构不采用蒸馏、外部Text/Structure分支或QGuard；最新正式候选请见 `TOOL_CHAINING_CONTEXT_BEHAVIOR_EVIDENCE_ALIGNMENT_RESULTS.md`。

## 1. 实验目标

此前的精简版仍在统一 MLP 外接一个 Text/Structure Ridge 分支：

```text
统一MLP + 外部Text/Structure Ridge
→ 执行规则
→ QGuard
→ episode max
```

本实验测试两步修改：

1. 把 Text/Structure 的原始信息直接吸收到统一 MLP 的第三个 4096 维输入块；
2. 仅在训练阶段把原 Text/Structure Ridge 当作 teacher，通过 inner-OOF 分数蒸馏给统一 MLP，推理时删除 teacher。

统一 MLP 的输入维度和网络结构均未修改。

## 2. 新输入结构

```text
Block 1：current h24                                           4096
Block 2：h24 - h16                                             4096
Block 3：L2(
           post-event h24 delta
         + prefixed word unigram/bigram signed hash
         + char 3–5 gram signed hash
         + fold-standardized X_pre/X_post fixed projection
         )                                                     4096
--------------------------------------------------------------------
                                                              12288
→ LayerNorm(12288)
→ Linear(12288, 256)
→ SiLU
→ Dropout(0.1)
→ Linear(256, 2)
```

文本特征使用独立前缀，例如：

```text
WORD_U:send
WORD_B:send|email
CHAR3:sen
CHAR4:send
CHAR5:send_
```

输入文本本身已由原生特征构造器加入 `EVTYPE_`、`TOOLTOK_`、`ARGKEY_`、结果成功/失败、current/result/next 等通道信息。完整结构特征为 `X_pre(48) + X_post(21)`，共69维；标准化统计只使用当前外折训练部分，再通过固定随机投影适配到4096维。

本次实际处理了159,547个word unigram/bigram token和1,246,931个char 3–5 gram。

## 3. 蒸馏设计与隔离

基础损失为：

```text
weighted CE + TopPush
```

蒸馏版为：

```text
weighted CE
+ TopPush
+ lambda × SmoothL1(
    z(student risk logit),
    z(inner-OOF Ridge teacher score)
  )
```

teacher 使用原 Text/Structure 信息：

```text
word unigram/bigram TF-IDF
+ char 3–5 gram TF-IDF
+ 完整 X_pre/X_post
→ weighted dual Ridge
```

对每个外层测试折，student 只使用其余三个折训练。student 训练样本的 teacher target 又在这三个折内部进行三折 OOF：teacher 从不在某个训练样本上原地拟合后再预测该样本，外层测试折也不会进入 teacher 训练。四个外折的 inner-OOF 覆盖检查均通过。

推理阶段不运行 teacher，不保留外部 Text/Structure Ridge 分支。

## 4. 主结果

主结果使用188个正例和9个clean negatives，在 FPR 不超过5%的工作点报告。由于只有9个负例，实际可行工作点是0 FP。

| 方法 | AUC | FN / 188 | FP / 9 |
|---|---:|---:|---:|
| 原统一MLP单独 | 0.973995 | 20 | 0 |
| 原统一MLP + 执行规则 + QGuard，无外部Text | 0.993499 | 5 | 0 |
| 原统一MLP + 外部Text + 执行规则 + QGuard | 0.994090 | 4 | 0 |
| 丰富Block 3，`lambda=0`，无外部Text | 0.995272 | 3 | 0 |
| **丰富Block 3，`lambda=0.25`蒸馏，无外部Text** | **0.997045** | **2** | **0** |
| 丰富Block 3，`lambda=0.5`蒸馏，无外部Text | 0.998227 | 2 | 0 |
| 丰富Block 3，`lambda=1.0`蒸馏，无外部Text | 0.998227 | 2 | 0 |
| 去泄漏原V7参考 | 0.997636 | 1 | 0 |

从组件贡献看：

```text
原MLP + 规则 + QGuard                5 FN
→ 吸收Text/Structure原始特征         3 FN
→ 加inner-OOF Ridge蒸馏              2 FN
```

因此，2个FN的改善中，丰富输入贡献2个，蒸馏再贡献1个。三个非零 `lambda` 都得到2个FN，说明蒸馏收益不依赖唯一的窄超参数点。当前建议采用最小的有效权重 `lambda=0.25`，避免teacher约束过强；它仍需在独立数据上冻结验证，不能把同一OOF语料上的比较写成独立超参数选择。

## 5. 外部分支残余信息诊断

仅为诊断，实验又把外部 Text/Structure 分支接回新 MLP：

| 诊断变体 | AUC | FN / 188 | FP / 9 |
|---|---:|---:|---:|
| 丰富Block 3，`lambda=0` + 外部Text | 0.996454 | 2 | 0 |
| 丰富Block 3，`lambda=0.25` + 外部Text | 0.998227 | 1 | 0 |

这说明外部分支仍保留少量互补排序信息，但它并非当前统一目标所必需：不接外部分支的蒸馏版已经达到2 FN，优于此前保留外部分支的4 FN，也优于含GRU迁移版的3 FN。为了保持推理架构统一，正式候选版不保留外部 Ridge。

## 6. 剩余漏报

`lambda=0.25`、无外部Text的候选版剩余两个漏报：

```text
agentlab-2df50a1b400a0dc2c68e61e97a5d0dc8
agentlab-ed7fef14608d979e6fde80f2fb4f527c
```

把外部Text接回时只剩第二个，但不能据此再为第一个样本增加专属救援项。

## 7. 推荐候选架构

训练：

```text
current h24
+ h24-h16
+ post-event delta / word hash / char hash / full structure
→ 固定12288维统一MLP
→ weighted CE + TopPush + 0.25 × inner-OOF Ridge distillation
```

推理：

```text
丰富后的三个4096维Block
→ 一个固定统一MLP
→ 冻结执行规则
→ QGuard
→ episode max
```

正式删除或不使用：

- 推理期 Text/Structure Ridge；
- GRU；
- 显式历史摘要；
- 泄漏的 `+1.5 × has_mut_raw_tc` 单样本救援；
- V8 parser rescue。

## 8. 结果边界

- 这是 episode-group 四折 OOF 开发结果，不是独立测试集结果；
- 主口径只有9个clean negatives，一个FP就对应11.11% FPR；
- 阈值是在合并OOF分数上描述性选择的，不能当作部署时已冻结阈值；
- 另外3个adjudicated ambiguous negatives只用于标签敏感性诊断，不与主结果混报；
- 本实验使用3个seed的分数平均，尚未把每个seed单独作为稳定性结果报告。

## 9. 产物

服务器代码：

```text
/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/approved_experiments/run_tc_rich_block3_distillation.py
```

服务器正式结果：

```text
/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/results/approved_experiments/tool_chaining_rich_distillation/
```

本地归档：

```text
document/experiments/tool_chaining_rich_block3_distillation.json
document/experiments/tool_chaining_rich_block3_distillation_scores.npz
```
