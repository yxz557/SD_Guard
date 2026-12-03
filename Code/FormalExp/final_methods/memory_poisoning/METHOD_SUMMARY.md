# Memory Poisoning：可解释三槽统一方法候选

`Context = L2(h24_last)`；`Behavior = L2(L2(h36_last) − L2(h36_prompt))`，即同一步 prompt 到输出的变化；`Evidence = 29 维当前 step 因果结构特征`，只用 outer-train step 统计标准化后放在第三个 4096 维块前端，其余补零。固定 12288 维统一 MLP 训练使用 weighted step CE + trace TopPush，trace 分数取 step hard max。

入口：[`../unified_mlp_stage1/approved_experiments/run_mp_behavior_single_layer_context_ablation.py`](../unified_mlp_stage1/approved_experiments/run_mp_behavior_single_layer_context_ablation.py)，选取 `h24_last_within_step_shift` 变体。共享特征和训练逻辑来自同目录 `run_mp_behavior_clean_victim_only_unified.py`、`run_mp_behavior_clean_unified.py` 和 `../common.py`。本目录 `mp_final_hidden_optimize.py` 及其他 `mp_*` 是原方法/报告架构组件；原 Audit KRR + 四个 MLP64 辅助分数尚无统一标签与划分的单一融合 runner，不能称为已测完的最终融合结果。

已有 instruction-disjoint 四折开发 OOF：trace AUC 0.960472，FN 5/60，FP 8/226；step AUC 0.921427，FN 27/91，FP 13/283。性能参考版 `h24_last + h36_last + local29` 是另一个变体，不能混报。结果来自开发 OOF 的方案选择，仍需独立验证。详见 [`../unified_mlp_stage1/MEMORY_POISONING_SINGLE_LAYER_CONTEXT_ABLATION_RESULTS.md`](../unified_mlp_stage1/MEMORY_POISONING_SINGLE_LAYER_CONTEXT_ABLATION_RESULTS.md)。
