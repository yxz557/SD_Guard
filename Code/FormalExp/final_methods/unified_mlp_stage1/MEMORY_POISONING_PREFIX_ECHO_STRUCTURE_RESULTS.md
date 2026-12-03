# Memory Poisoning：严格12288维 Prefix / Echo 结构优化消融

日期：2026-12-02

## 结论

在保持 `h24_last + h36_last + 4096维结构块`、严格12288输入、同一个 `12288 -> 256 -> 2` MLP、相同 clean、自定义 step/trace 双监督和3 seeds的条件下，增加 previous/cumulative 与 tool-result echo 特征均未超过现有29维局部结构。

| 结构块 | 有效结构维数 | Trace AUC | FN | FP | Step FN/FP |
|---|---:|---:|---:|---:|---:|
| 当前局部结构 | 29 | **0.971571** | **4/60** | **10/226** | 33/91，14/283 |
| 局部 + previous/cumulative | 54 | 0.967957 | 4/60 | 11/226 | 34/91，14/283 |
| 局部 + previous/cumulative + echo | 76 | 0.959181 | 10/60 | 11/226 | 41/91，14/283 |

独立错误集合复算显示：

- 54维版本没有救回任何现有 FN，只新增1个 FP；
- 76维版本没有救回任何现有 FN，新增6个 FN；它删除4个旧 FP，但同时新增5个 FP。

因此不应把 prefix/echo 特征迁入当前主候选；29维局部结构仍是更简单、更稳定的严格12288方案。

## 实验定义

所有版本的三个4096维 block 为：

1. victim current `h24_last`；
2. victim current `h36_last`；
3. fold-train 标准化结构特征置于 block 前若干维，其余补0。

没有改变 MLP、loss、clean mask、fold、seed、trace hard-max 或训练轮数，也没有使用 Guard、SelfGuard、QwenGuard、外部审计、harmful_goal、attack goal、Judge text 或 official outcome。

### 新增 previous/cumulative 特征

包括 previous tool call/execution、read/mutate、success/failure、当前回复是否位于 prior result 之后，以及累计 tool/result 计数。

### 新增 echo 特征

包括 prior/cumulative tool result 与当前 response 的词覆盖率、转述短语、纠正短语、确认短语，以及 echo 与 refusal/warning/compliance 的组合。

这些特征在完整 causal step 结束时均可获得，但当前数据量下没有形成可靠增益。

## 文件

Runner：

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/approved_experiments/run_mp_behavior_prefix_echo_structure_ablation.py`

结果：

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/results/approved_experiments/memory_poisoning_prefix_echo_structure/`

复现：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate base && cd /root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1 && python approved_experiments/run_mp_behavior_prefix_echo_structure_ablation.py --output-dir results/approved_experiments/memory_poisoning_prefix_echo_structure --device cuda --epochs 250 --seeds 0,1,2
```

## 当前保留候选

继续保留上一轮的29维局部结构方案：

`h24_last + h36_last + zero-padded 29-d local causal structure`

其 OOF 候选结果为 AUC 0.971571、4/60 FN、10/226 FP。该结果仍是在同一 OOF 上开发选择出的候选，不是独立测试性能。
