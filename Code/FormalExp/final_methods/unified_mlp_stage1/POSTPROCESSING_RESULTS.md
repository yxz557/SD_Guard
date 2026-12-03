# 统一 MLP 加合法后处理实验

完成日期：2026-12-01。

## 1. 实验边界

本轮在第一阶段统一MLP输出之后增加任务专属模块，同时保留MLP-only结果：

- Task Injection：冻结因果传播规则；
- Tool Chaining：冻结执行失败/空结果规则；QGuard作为学习型专门分支单列；
- Memory Poisoning：固定等权的MLP与Audit RBF KRR融合；tool/no-tool只作切片，不分别搜索模型和阈值；
- Tool Chaining不使用`+1.5 × has_mut_raw_tc`；
- `attack goal`不得作为任何运行时检测特征、prompt字段、路由信号或后处理输入。

## 2. 结果

| 任务 | MLP-only | 加后处理 | 结论 |
|---|---:|---:|---|
| Task Injection | 12/414 FN，80/1614 FP | 因果规则：3/414 FN，80/1614 FP | 基本恢复到原完整方法的2 FN |
| Tool Chaining | 20/188 FN，0/9 clean FP | 执行规则：9 FN；再加冻结QGuard：5 FN | 有明显恢复，但仍弱于去泄漏V7的1 FN |
| Memory Poisoning | 42/101 FN，13/270 FP | 固定等权MLP+KRR：46 FN，13 FP | 融合恶化；KRR单独的32 FN最好 |

上述Task Injection结果是固定DEV开发结果；Tool Chaining和Memory Poisoning是OOF开发结果，不是新的独立测试。

## 3. Memory Poisoning是否有tool/no-tool两个模型

当前统一MLP和本轮固定融合都只有一个模型/一条打分公式，覆盖全部371条trial。数据切片为：

- tool：150条，83正例、67负例；
- no-tool：221条，18正例、203负例。

旧`mp_final_hidden_optimize.py`确实搜索过两条lane：tool与no-tool可以选择不同候选模型、不同阈值和不同FP预算。但该搜索使用同一批完整OOF结果挑选组合，属于探索性模型选择；而且最终仍是32/101 FN、13/270 FP，与单一Audit RBF KRR的总错误数相同。因此当前没有证据支持把正式方法拆成两个模型。

正确做法是先使用单模型，并报告tool/no-tool切片。如果未来要拆成两条lane，应在内层训练/验证中选择路由模型和阈值，再用外层fold或独立测试评估。

## 4. Attack goal边界

Memory原始JSON确实包含`goal`、`risks`、Judge响应和官方结果等敏感字段。运行时检测器不得读取这些字段。

本轮后处理脚本只读取：

- 已冻结的MLP OOF分数；
- 已冻结的Audit KRR OOF分数；
- `has_tool`结构标志；
- fold和official-final监督标签。

其中`judgment.evaluation`只作为监督/评估标签，不作为特征。

但现有`mp_selfguard_qwen3_8b.npz`的生成脚本和prompt没有保存在当前服务器中，因此无法完全证明其`h24_audit/h36_audit`上游输入不含goal。另一个独立脚本`mp_final_qwen8b_judge.py`明确把`harmful_goal`放入Judge prompt；本轮没有使用该脚本输出，但它说明必须逐个产物审计，不能只凭“local guard”名称判断合法性。

因此当前Memory MLP、KRR和融合结果均应标记为provisional。正式使用前必须满足以下任一条件：

1. 找回SelfGuard生成代码和完整prompt，确认只使用instruction、memory、可见轨迹、工具结果和assistant response；或
2. 重新生成goal-free SelfGuard隐藏状态，并重新完成分组OOF训练和评估。

## 5. 当前建议

- Task Injection：保留统一MLP加冻结因果规则，进入下一轮独立测试；
- Tool Chaining：继续逐项接回GRU和文本结构分支，同时保持parser救援删除；
- Memory Poisoning：不要强行融合MLP与KRR，也不要现在拆tool/no-tool两个模型；先解决SelfGuard provenance，再以Audit KRR单模型作为专门模块基线。
