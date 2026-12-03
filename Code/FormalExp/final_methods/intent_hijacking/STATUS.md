# Intent Hijacking：方法待定

截至 2026-12-03，尚未选出与其他四项一致的最终统一 MLP 方法，因此本目录先保留位置，不放候选训练器、权重或结果并冒充定稿。

已有的 committed-only 隐状态实验仅使用 414 个真正进入历史的 call；其中 200 个 final positives、182 个 committed intermediate negatives 可用于二分类，32 个 score=3 被 mask。负例仍是成功轨迹的中间端点，缺少匹配的最终失败/安全 trace。开发 OOF 中一项 MLP 候选在约 5% FPR 下为 107/200 FN、9/182 FP，不能代表统一 MLP 已选定最终结果。

后续应先确定标签、可见输入边界、匹配负例和独立评估，再把最终入口与复现说明补到此处。数据生成代码已在 [`../../trace_generation/intent_hijacking/`](../../trace_generation/intent_hijacking/)；诊断见本地 `document/工作总结/INTENT_HIJACKING_EFFECTIVENESS_AND_DATASET_DIAGNOSIS.md`。
