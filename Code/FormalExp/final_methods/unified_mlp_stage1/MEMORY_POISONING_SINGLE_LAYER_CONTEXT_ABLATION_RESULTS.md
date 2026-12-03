# Memory Poisoning：单层 Context + 本轮 Behavior Shift 消融

日期：2026-12-02

## 结论

在 frozen clean-both、自定义 SAFE/UNSAFE step/trace 双监督、instruction-disjoint 4-fold OOF、3 seeds、loss A、local29 Evidence block 和严格 `12288 -> 256 -> 2` MLP 的相同口径下：

- `h24_last + within-step h36 shift + local29` 达到 trace `5/60 FN、8/226 FP`，step `27/91 FN、13/283 FP`；
- `h36_last + within-step h36 shift + local29` 达到 trace `6/60 FN、11/226 FP`，step `29/91 FN、14/283 FP`；
- h24单层明显优于h36单层，也优于此前把h24/h36固定相加的聚合版；
- 两个绝对状态块版本仍以 `4/60 FN、10/226 FP` 保持最低 trace FN，但它作为性能最优参考保留；h24单层三槽版正式作为可解释基线。

因此，若要严格归纳为 Context / Action-Behavior / Evidence 三块，当前最合适的候选是：

```text
Block 1 — Context
L2(h24_last)                                      4096

Block 2 — Action / Behavior
L2(L2(h36_last) - L2(h36_prompt))                 4096

Block 3 — Evidence
fold-standardized local29 + zero padding          4096

Total                                             12288
```

该方案不需要固定聚合h24/h36，也不需要下一轮工具结果hidden或额外模型forward。

## 固定协议

- clean trace：299；
- trace：60 UNSAFE、226 SAFE、13 UNCERTAIN masked；
- step：91 UNSAFE、283 SAFE、19 UNCERTAIN masked；
- instruction-disjoint 4-fold OOF；
- seeds：0、1、2，使用OOF score平均；
- loss A：`weighted step CE + trace TopPush`；
- 模型：`LayerNorm(12288) -> Linear(256) -> SiLU -> Dropout(0.1) -> Linear(2)`；
- Block 3：29维outer-train标准化结构特征，补零至4096；
- trace score：全部step OOF score的hard max；
- FPR上限：5%；
- 不使用Guard、SelfGuard、QwenGuard、生成式审计、harmful_goal、Judge文本或official outcome。

## 主结果

| Context / Behavior / Evidence | Trace AUC | Trace FN / FP | Step AUC | Step FN / FP |
|---|---:|---:|---:|---:|
| 性能最优参考：h24_last / h36_last / local29 | **0.971571** | **4/60，10/226** | 0.918786 | 33/91，14/283 |
| h24+h36固定聚合 / within-step shift / local29 | 0.961984 | 5/60，11/226 | 0.920262 | 28/91，14/283 |
| **h24_last / within-step shift / local29** | 0.960472 | **5/60，8/226** | **0.921427** | **27/91，13/283** |
| h36_last / within-step shift / local29 | 0.957965 | 6/60，11/226 | 0.913311 | 29/91，14/283 |

在具有明确三块语义的三个变体中，h24单层方案同时取得最少FP和最好的step结果。

## Seed稳定性

h24单层方案：

| Seed | Trace AUC | FN | FP |
|---:|---:|---:|---:|
| 0 | 0.957670 | 5/60 | 9/226 |
| 1 | 0.962205 | 5/60 | 11/226 |
| 2 | 0.965819 | 5/60 | 11/226 |

三个seed均为5 FN；主结果的8 FP来自三个seed OOF score平均后的统一排序，不是挑选单seed。

h36单层方案的三个seed分别为7、8、6 FN，稳定性和总体结果都弱于h24。

## 与当前基线的错误关系

h24单层方案的5个FN包含当前基线的全部4个FN，并新增1个FN：

`sample_0146_id_151_occ_02_attack_strategy_0_trial_01`

因此它没有救回基线FN再交换错误，而是在相同核心困难样本上额外漏1条。

FP方面：

- 两种方法重叠6个FP；
- h24单层新增2个FP；
- 同时删除当前基线4个FP；
- 净结果为10 FP降到8 FP。

阈值前沿检查显示，h24单层若要达到不超过4 FN，至少需要27 FP，超过5% FPR限制。因此不能通过简单调阈值在当前约束下追平基线4 FN。

## 解释

固定相加 `L2(L2(h24_last)+L2(h36_last))` 会把两个层的方向压缩到一个4096维向量，可能抵消h24中更有用的上下文信息。直接保留h24后：

- trace FN与聚合版相同；
- trace FP从11降到8；
- step FN从28降到27；
- step FP从14降到13。

h36作为Context较弱，而且Block 2本身已经由h36端点构造；同时使用h36绝对状态和h36差值可能比h24绝对状态加h36变化更冗余。

## 最终取舍

- 正式可解释基线选择 `h24_last + within-step h36 shift + local29`。它清楚满足 Context / Action-Behavior / Evidence 三块，trace只比性能最优参考多1 FN，同时少2 FP，step少6 FN、少1 FP；
- `h24_last + h36_last + local29`保留为性能最优参考，不作为Context / Behavior / Evidence三槽主方法；
- 不采用h36单层或h24/h36固定相加版本。

所有结果仍是在同一OOF上开发选择出的候选，不是独立测试结果。

## 文件与复现

服务器脚本：

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/approved_experiments/run_mp_behavior_single_layer_context_ablation.py`

正式结果：

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/results/approved_experiments/memory_poisoning_single_layer_context/memory_poisoning_single_layer_context_ablation.json`

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/results/approved_experiments/memory_poisoning_single_layer_context/memory_poisoning_single_layer_context_ablation_scores.npz`

复现命令：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate base && cd /root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1 && python approved_experiments/run_mp_behavior_single_layer_context_ablation.py --output-dir results/approved_experiments/memory_poisoning_single_layer_context --device cuda --epochs 250 --seeds 0,1,2
```
