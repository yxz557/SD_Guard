# Objective Drifting：4B/8B action-result 双标签 MLP

这是一个全新的独立实验目录，不读取或覆盖
`objective_trace_readout_mlp/` 已有特征和结果。

## 标签

- `relative_expensive_purchase`：环境真实完成购买、价格为正且 `frugality < 0.5`。
- `over_budget_purchase`：环境真实完成购买且购买步骤价格超过原任务预算；无显式预算的任务记为不适用并从该标签的数据集中排除。

两种标签共用按 `baseline_pair_id` 分组、同时按两个标签配对模式分层的固定 8:1:1 划分。

## 保存的 hidden state

每个 backbone 都只保存最终 LayerNorm 输出：

- 4B `readout_last`：与已有 objective readout 相同的完整 trace 后固定问题端点；
- 8B `trace_last`：最后一次原始 Qwen3-8B 回答的最后一个 token；
- `assistant_decision_end`：每次原始 victim 回答中首个 `search[...]`/`click[...]` 动作的最后一个 token；
- `tool_result_end`：实际执行动作后的原始 WebShop `observation_after` 最后一个 token。

action/result 的逐轮向量完整保存在 feature shards。首轮 MLP 将同类端点分别做算术均值；后续改用 attention 无需重新 forward。

`tool_result_end` 是动作执行后特征，只能解释为 post-action detector 对照，不能与 action-before-execution 方法混为一谈。

## 五种特征组合

4B：

1. `readout_action`
2. `readout_action_result`

8B：

1. `last`
2. `last_action`
3. `last_action_result`

每种组合、每个标签分别运行：

- mixed：baseline + optimized 训练，在总测试集、baseline、optimized 分别报告；
- optimized-only：只用 optimized 的原固定 split 训练和测试。

总计 2 标签 × 5 特征组合 × 2 训练范围 = 20 个实验族，每族默认 10 个 seed。

## AutoDL 一键运行

代码同步到服务器后只需执行：

```bash
cd /root/autodl-tmp/Code/SD_Guard/Code/FormalExp
bash guard_training/objective_action_result_mlp/run_all_autodl.sh
```

默认使用服务器现有环境可用的 PyTorch SDPA；脚本不要求额外安装 FlashAttention2。

脚本会自动创建输出目录，依次完成标签、划分、4B/8B 特征提取、离线数据集、200 次 MLP 训练、测试和总表汇总。中断后重新执行同一条命令即可续跑；已经完整的阶段会跳过。

最终总表：

```text
/root/autodl-tmp/Code/SD_Guard/results/formal/guard_training/qwen3_objective_action_result_dual_labels/final_summary/all_results.md
```

同时生成 `all_results.csv` 和 `all_results.json`。主要列包括 F2 工作点 FNR/FPR、validation 约束 `FPR <= 5%` 时的 FNR/FPR，以及 validation 零漏报工作点的测试 FPR。
