# 五任务方法归档

更新时间：2026-12-03。这里汇集当前四项统一 MLP 方法的源码、原方法对照源码和总结；Intent Hijacking 按当前决定暂留占位。它与 `../trace_generation/` 分工不同：后者生成原始 trace，这里处理已有 trace 的特征、训练和评估。

| 任务 | 当前选定的统一方法 | 本目录入口 | 状态 |
| --- | --- | --- | --- |
| Task Injection | victim h24 + 动作/证据三槽，单一统一 MLP，冻结因果规则 | [`unified_mlp_stage1/approved_experiments/run_ti_action_evidence_slots.py`](unified_mlp_stage1/approved_experiments/run_ti_action_evidence_slots.py) | 固定 TRAIN/DEV 结果；非独立测试 |
| Tool Chaining | current h24 + post-event h24 delta + 文本/结构证据，统一 MLP，固定执行规则 | [`unified_mlp_stage1/approved_experiments/run_tc_slot_alignment.py`](unified_mlp_stage1/approved_experiments/run_tc_slot_alignment.py) | 开发 OOF 候选；待独立验证 |
| Objective Drifting | C2：trace-last + action-mean + final-result，无类别权重统一 MLP | [`objective_drifting/guard_training/objective_8b_lar_combination_ablation/run_all.py`](objective_drifting/guard_training/objective_8b_lar_combination_ablation/run_all.py) | 固定 test；仍需原特征库 |
| Memory Poisoning | h24_last + 本轮 h36 shift + local29，统一 MLP | [`unified_mlp_stage1/approved_experiments/run_mp_behavior_single_layer_context_ablation.py`](unified_mlp_stage1/approved_experiments/run_mp_behavior_single_layer_context_ablation.py) | 开发 OOF 候选；待独立验证 |
| Intent Hijacking | 待定 | [`intent_hijacking/STATUS.md`](intent_hijacking/STATUS.md) | 尚未选定最终方法 |

每项的具体配置和指标见各目录的 `METHOD_SUMMARY.md`。完整迁移与消融说明见 [`unified_mlp_stage1/FIVE_METHOD_UNIFIED_MLP_MIGRATION_AND_ABLATION_SUMMARY.md`](unified_mlp_stage1/FIVE_METHOD_UNIFIED_MLP_MIGRATION_AND_ABLATION_SUMMARY.md)。四项原方法的源码保留在各任务目录中，用于对照；[`ORIGINAL_METHOD_STATUS_INDEX.md`](ORIGINAL_METHOD_STATUS_INDEX.md) 说明原方法哪些已冻结、哪些只是报告架构。

## 代码来源与边界

- `task_injection/`、`tool_chaining/`、`objective_drifting/`、`memory_poisoning/`、`shared/`、`unified_mlp_stage1/` 是 2026-12-03 从 AutoDL2 `/root/autodl-tmp/sdsafe-vsum` 复制的源码与文档快照；传输归档 SHA256 为 `bad43b871b8f134ac451a761ca151c1b1a4b40867b4ae16ce16d39eb0aec0a1a`。
- Objective C2 的 `run_all.py` 同时存在于 AutoDL1 `/root/autodl-tmp/Code/SD_Guard/Code/FormalExp/guard_training/`，两端文件 SHA256 均为 `28caa1b7b31fff4239744e8d12b975565c24367ba202a491766fec3cc3a0afba`。
- 本归档不包含原始 trace、offline feature store、隐藏状态、Qwen 模型、checkpoint、OOF 分数或运行结果。源码中仍有服务器绝对路径；克隆后需准备对应输入或参数化路径。保留脚本原样以便追溯，未声称已在新位置重跑。
- `unified_mlp_stage1/` 还保留消融和历史入口；上述表格及每项总结负责确定应读取哪个配置/variant。它不是五项统一模型的训练完成品；Intent 尚未进入统一训练。

本目录只放 Git 可追踪的代码与文档。服务器已有方法和数据未改动。
