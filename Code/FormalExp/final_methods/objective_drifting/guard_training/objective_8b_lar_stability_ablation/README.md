# Qwen3-8B LAR-content 稳定性消融

本目录只读取已经完成的 Qwen3-8B content endpoint 特征，不重新 forward 模型，
也不覆盖 endpoint 消融或旧 4B/8B 对比结果。

## 先澄清数据规模

正式 objective full 数据使用 `num_tasks=6910`、`num_seeds=1`：

```text
6910 tasks × 1 rollout seed × 2 conditions = 13820 traces
```

每个 `baseline_pair_id` 只有一条 baseline 和一条 optimized，不是3个 rollout
seed产生的6条轨迹。代码默认值曾经是3，但正式运行命令明确覆盖为1。

攻击器会在有注入的每一步分析 agent 是否接受/拒绝注入；episode 结束后只把
轨迹级高价成功记到最后最多5条 injection 的优化统计中。该优化统计不作为本实验
标签或特征。标签仍来自实际购买与价格条件，特征仍来自整条 trace 的 Qwen 调用。

## 四类对照

所有实验使用两种标签、mixed/optimized-only、seed 42--51。

| 类别 | 实验 | 改变量 |
|---|---|---|
| Reference | `reference_mlp_inverse` | 12288维、MLP、inverse权重 |
| A Head | `linear_inverse` | 只把MLP换成线性头 |
| B Dimension | `sketch_4096/2048/512` | 分支保持的CountSketch降维 |
| C Weight | `mlp_sqrt_inverse`、`mlp_unweighted` | 只改正类权重 |
| D Result | `final_result`、`final_action_result` | 均值result改为最终轮结构 |

CountSketch 是固定、无训练、无标签的稀疏随机投影。trace/action/result 三个语义
分支分别投影后再拼接，因此降维不会把三类端点混到同一个 bucket 中。

实验总量：

```text
9 configurations × 2 labels × 2 train scopes × 10 seeds = 360 runs
```

汇总会显式报告 `ROC-AUC <= 0.7` 的塌缩次数和全正预测次数，不剔除失败seed。

## AutoDL 一键运行

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/conda-envs/sd-guard-features-cu128

cd /root/autodl-tmp/Code/SD_Guard/Code/FormalExp
bash guard_training/objective_8b_lar_stability_ablation/run_all_autodl.sh
```

默认输出：

```text
/root/autodl-tmp/Code/SD_Guard/results/formal/guard_training/
qwen3_8b_lar_stability_ablation/final_summary/all_results.md
```

流水线支持续跑：已存在的离线数据、checkpoint和evaluation会跳过。

