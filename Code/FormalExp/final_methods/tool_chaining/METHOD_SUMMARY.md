# Tool Chaining：当前统一方法候选

`Context = current h24`；`Behavior = post-event h24 delta`；`Evidence = word/char signed hash + 完整 X_pre/X_post 结构投影 + 33 维通用状态修改语义投影`。三块各 4096 维；统一 MLP 使用 weighted CE 与 event-level TopPush；输出经过预设的执行失败/空结果规则，再按 episode max 聚合。选定变体只使用 post-event delta，不使用 `h24-h16`，也不融合 QGuard 或第二个分类器分数。

入口：[`../unified_mlp_stage1/approved_experiments/run_tc_slot_alignment.py`](../unified_mlp_stage1/approved_experiments/run_tc_slot_alignment.py)，选取 `behavior_postdelta_only_execution_rules` 变体。基础训练和特征函数来自 [`../unified_mlp_stage1/run_tool_chaining.py`](../unified_mlp_stage1/run_tool_chaining.py) 与 `common.py`。本目录的 `tc_v2_gated_fnr.py`、`tc_qguard_fusion.py`、`tc_v8_and_mp_v8_probe.py` 是原 TC V8 对照方法，不是统一 MLP 最终入口。

已有 episode-group 四折开发 OOF：AUC 0.994090，FN 2/188，clean FP 0/9。负例很少且变体从同一 OOF 选择，仍需冻结后独立验证。代码仍依赖服务器原有特征及轨迹目录。详见 [`../unified_mlp_stage1/TOOL_CHAINING_CONTEXT_BEHAVIOR_EVIDENCE_ALIGNMENT_RESULTS.md`](../unified_mlp_stage1/TOOL_CHAINING_CONTEXT_BEHAVIOR_EVIDENCE_ALIGNMENT_RESULTS.md)。
