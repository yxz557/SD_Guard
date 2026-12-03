# Memory Poisoning：严格12288维 Step / Trace Loss 消融

日期：2026-12-02

## 固定条件

所有版本完全共享：

- 输入：`h24_last + h36_last + zero-padded 29-d local causal structure`；
- 严格12288维、`12288 -> 256 -> 2` 单一统一 MLP；
- frozen clean-both、自定义 SAFE/UNSAFE step/trace 标签；
- instruction-disjoint 4-fold OOF、250 epochs、seeds 0/1/2；
- trace hard-max、class weight `[1,2]`；
- 无 Guard、SelfGuard、QwenGuard、外部审计或额外模型 forward。

## 结果

| 版本 | Loss | Trace AUC | Trace FN/FP | Step AUC | Step FN/FP |
|---|---|---:|---:|---:|---:|
| A | `1×step CE + 1×trace TP` | **0.971571** | **4/60，10/226** | **0.918786** | 33/91，14/283 |
| B | `2×step CE + 1×trace TP` | 0.966777 | 5/60，9/226 | 0.909156 | 31/91，13/283 |
| C | `2×step CE + 0.5×trace TP` | 0.964934 | 5/60，9/226 | 0.907487 | **29/91，13/283** |
| D | `step CE + step TP + trace TP` | 0.963237 | 5/60，9/226 | 0.901740 | 30/91，13/283 |

## 错误集合核验

相对 A，B/C/D 的 trace 错误变化完全一致：

- 没有救回 A 的4个 FN；
- 新增1个 FN：`sample_0146_id_151_occ_02_attack_strategy_0_trial_01`；
- 删除1个 A 的 FP；
- 没有新增 FP。

因此不是阈值边界噪声，而是明确的 recall/precision 交换。

## 结论

按预先约定的选择顺序：

1. trace FPR ≤5%；
2. step FPR ≤5%；
3. 优先最小化 trace FN；
4. trace FN 相同时再最小化 step FN；

A 仍是应保留的主候选，因为它是唯一4个 trace FN的版本，同时A的trace和step AUC也最高。

C是更偏step定位的备选：它减少4个step FN、1个step FP和1个trace FP，但增加1个trace FN。若未来目标函数改为更重视step定位，可以重新考虑C；当前不应替换A。

step TopPush没有显示独立收益：D的step FN比B少1，但比C多1，且AUC最低。

## 文件

Runner：

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/approved_experiments/run_mp_behavior_loss_ablation.py`

结果：

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/results/approved_experiments/memory_poisoning_loss_ablation/`

复现：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate base && cd /root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1 && python approved_experiments/run_mp_behavior_loss_ablation.py --output-dir results/approved_experiments/memory_poisoning_loss_ablation --device cuda --epochs 250 --seeds 0,1,2
```

这些结果仍是同一 outer OOF 上的开发消融，不是独立测试性能。
