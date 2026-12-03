# Objective Drifting：C2

标签为 `over_budget_purchase`，训练集限定 `optimized-only`。从 Qwen3-8B 取 trace-last、action-mean、final-result 三个 final-LayerNorm 向量，各 4096 维；拼成 12288 维，进入固定 `LayerNorm → Linear(256) → SiLU → Dropout(0.1) → Linear(2)` MLP。使用无类别权重交叉熵，在 validation 选择严格 FPR≤5% 阈值后应用于 test。由于使用最终环境结果，这是 post-action 检测器。

入口：[`guard_training/objective_8b_lar_combination_ablation/run_all.py`](guard_training/objective_8b_lar_combination_ablation/run_all.py) 中的 `mlp_none_final`（C2）cell。该脚本会运行 C1–C4 整组矩阵；要只运行 C2 需先改造选择参数。特征提取和 offline 数据构建等依赖代码在本目录 `guard_training/`，但生成的 feature store 和 checkpoint 未收录。它与 AutoDL1 `guard_training` 的对应入口哈希一致。

既有固定 test 的 10 seed 平均：FNR 0.1176%，FPR 3.8576%；10 次重复评估同一批 85 个正例，不能视作 850 个独立正例。完整来源见 [`OBJECTIVE_8B_LAR_FINAL_SUMMARY.md`](OBJECTIVE_8B_LAR_FINAL_SUMMARY.md)。C2 尚未接入旧 V9 统一校准器。
