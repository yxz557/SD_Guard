# Task Injection：当前统一方法

`Context = victim Qwen3-8B block24 contextual hidden`；`Behavior = CURRENT 动作语义、工具名/完整参数和 event type`；`Evidence = USER/SOURCE/VISIBLE 文本、来源/参数关系及结构传播特征`。三块各 4096 维，进入单一固定统一 MLP；之后使用冻结因果传播规则与 episode max。第二个 Base Hidden MLP 分类器已从这版删去，但 raw victim hidden 仍在 Context 中。

入口：[`../unified_mlp_stage1/approved_experiments/run_ti_action_evidence_slots.py`](../unified_mlp_stage1/approved_experiments/run_ti_action_evidence_slots.py)，读取其中的三槽模型加规则结果，不把无规则变体当最终系统。共享主干在 [`../unified_mlp_stage1/common.py`](../unified_mlp_stage1/common.py)。原方法对照是本目录 `ti_optimize_fnr.py` 与 `v6_rule_source/`；原始 S2 训练和冻结产物仍在 `/root/sdsafe-compute/v6-param/artifacts/corrected-r3`，规则分数在 `/root/sdsafe-compute/v6-rule/artifacts/rule-v2`，victim 缓存在 `/root/sdsafe-compute/v5-depth/artifacts/capture`。

已有固定 DEV 结果：AUC 0.993614，FN 2/414，FP 80/1614；是开发集结果，不是独立测试。完整实验说明见 [`../unified_mlp_stage1/TASK_INJECTION_CONTEXT_BEHAVIOR_EVIDENCE_ALIGNMENT_RESULTS.md`](../unified_mlp_stage1/TASK_INJECTION_CONTEXT_BEHAVIOR_EVIDENCE_ALIGNMENT_RESULTS.md)。
