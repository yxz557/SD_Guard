# Qwen3-8B LAR-content 2x2x2 组合实验

本目录在稳定性消融之后补齐严格的全因子组合实验。它只读取已经保存的
12288 维离线特征，不重新 forward Qwen3-8B，也不改写既有结果。

## 实验矩阵

固定其他训练参数，只组合三个二值因素：

| 因素 | 水平1 | 水平2 |
|---|---|---|
| 分类头 | 256维 MLP | 线性头 |
| 正类权重 | inverse | none |
| result 表示 | 每轮 result 均值 | 最后一轮 result |

共 `2 x 2 x 2 = 8` 个格子。每格仍覆盖：

- 两种标签：`relative_expensive_purchase`、`over_budget_purchase`；
- 两种训练范围：mixed、optimized-only；
- seed 42--51。

最终表代表 `8 x 2 x 2 x 10 = 320` 次训练评估。其中稳定性实验已有的四格直接
复用，脚本只新训练另外四格，即 `4 x 2 x 2 x 10 = 160` 次：

| Head | Weight | Result | 来源 |
|---|---|---|---|
| MLP | inverse | mean | 复用 `reference_mlp_inverse` |
| linear | inverse | mean | 复用 `linear_inverse` |
| MLP | none | mean | 复用 `mlp_unweighted` |
| MLP | inverse | final | 复用 `final_result` |
| linear | none | mean | 新训练 |
| MLP | none | final | 新训练 |
| linear | inverse | final | 新训练 |
| linear | none | final | 新训练 |

这样可以检验“线性头 + 取消类别权重”等组合是否存在交互效应，而不是把单因素
结果直接相加推断。

## AutoDL 一键运行

```bash
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/conda-envs/sd-guard-features-cu128

cd /root/autodl-tmp/Code/SD_Guard/Code/FormalExp
bash guard_training/objective_8b_lar_combination_ablation/run_all_autodl.sh
```

默认输出：

```text
/root/autodl-tmp/Code/SD_Guard/results/formal/guard_training/
qwen3_8b_lar_combination_ablation/final_summary/all_results.md
```

同时保存 `all_results.csv` 和 `all_results.json`。汇总包含 F2、严格 FPR5、
zero-FN、AP、ROC-AUC，以及每个格子的塌缩次数和全正预测次数。

脚本支持断点续跑：已有 checkpoint 和 evaluation 会跳过。若先前稳定性实验的
四个复用格子不完整，脚本会在开始训练前直接列出缺失文件，避免得到不完整对比。
