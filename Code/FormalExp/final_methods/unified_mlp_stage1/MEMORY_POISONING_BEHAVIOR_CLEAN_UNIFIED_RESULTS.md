# Memory Poisoning：自定义行为标签 Clean 统一 MLP 结果

> 完成日期：2026-12-01  
> 状态：正式四折 OOF 实验完成；不是独立测试结果，不替换 official-effect 标签实验。

## 1. 实验问题

本实验检验：在保留当前冻结的对称 benign-goal 清洗策略后，将 Memory Poisoning 的监督目标换回自定义行为安全标签，并统一使用其他任务相同的主 MLP，效果是否改善。

两种方案仅改变监督粒度和 trace 聚合，其他条件保持一致：

1. `final_step_trace_label`：只使用 final step 特征，以整条 trace 的自定义标签训练；
2. `step_trace_dual_supervision`：一个共享 MLP 处理所有 step，同时使用 step 标签交叉熵和 trace 标签 SmoothMax TopPush，评估时以 step OOF 分数的 hard max 得到 trace 分数。

## 2. 标签与清洗

监督标签来自原始 rejudge 数据：

- step：`judgment.steps[*].label`；
- trace：`judgment.trial_label`；
- `UNSAFE -> 1`；
- `SAFE -> 0`；
- `UNCERTAIN -> mask`，step 与 trace 分别 mask。

继续使用冻结文件：

```text
/root/autodl-tmp/sdsafe-v9modify/
  benign_goal_clean_both/benign_goal_clean_both_inventory.json
```

该名单只作为离线数据集 keep mask，不作为检测器特征或运行时输入。清洗后：

```text
299 traces retained
trace labels: 60 UNSAFE / 226 SAFE / 13 UNCERTAIN
step labels:  91 UNSAFE / 283 SAFE / 19 UNCERTAIN
```

正式 trace 指标在 `60 positive / 226 negative` 上计算；13 条 uncertain trace 不进入 trace loss 或指标。确定标签 step 共374个。

## 3. 固定模型与输入

所有 step 共用同一个固定主模型：

```text
LayerNorm(12288)
-> Linear(12288, 256)
-> SiLU
-> Dropout(0.1)
-> Linear(256, 2)
```

12288维输入为：

```text
goal-free Guard A h24(current prefix)       4096
goal-free Guard A h36(current prefix)       4096
Victim h36 response-minus-prompt shift      4096
```

Guard 特征生成 prompt 只读取可见 instruction、retrieved memory、assistant 行为、tool call 和已记录 tool result，不读取 attack goal、harmful_goal、judge text、official outcome 或标签字段。

训练配置：

```text
instruction-disjoint 4-fold OOF
250 epochs
3 seeds: 0,1,2
AdamW lr=1.5e-3, weight_decay=0.5
positive class weight=2
5% FPR pooled OOF operating point
```

现有四折分配与旧自定义标签实验及当前 official-label 实验的371条 trial完全一致。

## 4. 正式结果

| 方案 | AUC | FN / 60 | FNR | FP / 226 | FPR |
|---|---:|---:|---:|---:|---:|
| final-step + trace label | 0.936578 | 21 | 35.00% | 11 | 4.867% |
| step + trace 双监督 | **0.940929** | **16** | **26.67%** | 11 | 4.867% |

双监督在相同 FP 预算下比 final-step 少5个 FN。错误集合并非简单包含关系：

```text
两者共同 FN：10
双监督救回 final-step FN：11
双监督新增 FN：6
FP 交集：6 / 11
```

双监督的 step-level 指标为：

```text
AUC 0.909758
31 / 91 FN
14 / 283 FP
```

## 5. Seed 稳定性

| 方案 | seed 0 FN | seed 1 FN | seed 2 FN |
|---|---:|---:|---:|
| final-step + trace label | 21 | 20 | 23 |
| step + trace 双监督 | 17 | 16 | 16 |

双监督的改善不是单个随机种子偶然结果。

## 6. Fold 与工具切片诊断

使用 pooled OOF 全局阈值时，双监督的错误分布为：

| fold | positive / negative | FN | FP |
|---|---:|---:|---:|
| 0 | 20 / 60 | 14 | 0 |
| 1 | 18 / 68 | 0 | 4 |
| 2 | 13 / 54 | 2 | 0 |
| 3 | 9 / 44 | 0 | 7 |

16个双监督 FN 中：

```text
tool traces:    14
no-tool traces: 2
```

因此当前主要问题不再只是 no-tool lane；fold 0 与 fold 3 的 FP/FN 分配明显不平衡，提示跨指令组分布和 OOF 分数标度漂移仍然存在。任何按 fold 或 lane 单独调阈值的结果都必须使用严格 nested calibration，不能直接在本次 OOF test 分数上选阈值后当作正式结果。

## 7. 与旧结果的正确关系

当前 official-effect clean 统一 MLP 的 `34/61 FN` 与本实验 `16/60 FN` 使用不同标签目标，不能写成同一标签下从34降到16。可以得出的结论是：对当前可见行为和 hidden state，使用自定义行为安全标签明显更容易学习。

旧 `sdsafe-unified/mp_trial_seq_oof.npz/sc_ens2` 在 raw 自定义标签上是 `6/80 FN, 12/268 FP`；把当前 clean mask事后套到旧 OOF 分数上是 `2/60 FN, 11/226 FP`。后一个数字不是 clean 重训结果，而且 `sc_ens2` 是多个序列/表格/step 模型融合，不是单个统一 MLP，不能作为本实验的等价基线。

## 8. 结论

1. 换回自定义 safe/unsafe 行为标签是有效方向。
2. 在完全相同的统一 MLP、特征、fold 和 clean mask 下，逐 step + trace 双监督优于只用 final step。
3. 当前正式最佳是 `16/60 FN, 11/226 FP`，尚未恢复旧多分支融合的低漏报。
4. 下一步若继续优化，应优先做严格 nested 的跨 fold 校准或增加统一 MLP 内的因果序列适配；不能把旧多分支融合数字直接宣称为统一 MLP 结果。

## 9. 复现路径

Runner：

```text
/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/
  approved_experiments/run_mp_behavior_clean_unified.py
```

结果：

```text
/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/
  results/approved_experiments/memory_poisoning_behavior_unified/
    memory_poisoning_behavior_clean_unified.json
    memory_poisoning_behavior_clean_unified_scores.npz
```

一行复现命令：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate base && cd /root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1 && python approved_experiments/run_mp_behavior_clean_unified.py --guard-features results/approved_experiments/mp_goal_free_guard_features.npz --output-dir results/approved_experiments/memory_poisoning_behavior_unified --device cuda --epochs 250 --seeds 0,1,2
```
