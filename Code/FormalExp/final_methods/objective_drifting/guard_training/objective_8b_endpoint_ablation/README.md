# Objective Drifting 8B 正文末端与 im-end 消融

这是一个新的独立实验目录，不读取或覆盖已经完成的
`objective_action_result_mlp/` 特征与训练结果。

## 实验问题

旧 8B LAR 保存的是正文结束位置：

- 最后一轮回答正文末 token；
- 每轮 victim action 的正文末 token，通常为 `]`；
- 每轮环境结果正文末 token。

旧特征没有保存 `<|im_end|>` 的隐藏状态，因此本实验必须重新执行一次
Qwen3-8B forward。新的提取器会在同一次 forward 中同时抓取正文末端和
`<|im_end|>`，不会为三种离线组合重复运行 8B。

## 三种 LAR 组合

1. `lar_content`
   - `trace_content_last`
   - mean(`action_content_end`)
   - mean(`result_content_end`)
2. `lar_eot`
   - `trace_eot`
   - mean(`action_eot`)
   - mean(`result_eot`)
3. `lar_both`
   - 同时拼接上述六个向量。

Qwen3-8B hidden size 为 4096，因此三个输入维度分别为 12288、12288 和
24576。所有端点均取最终 LayerNorm 输出。

## 实验矩阵

- 标签：`relative_expensive_purchase`、`over_budget_purchase`；
- 特征：`lar_content`、`lar_eot`、`lar_both`；
- 训练范围：mixed、optimized-only；
- 每族 10 个 seed（42 至 51）。

总计：

```text
2 标签 × 3 特征 × 2 训练范围 × 10 seeds = 120 次训练
```

数据仍使用固定 `baseline_pair_id` 成对分层 8:1:1 划分，baseline 与
optimized 不会跨 split。

## AutoDL 一键运行

代码同步到服务器后执行：

```bash
cd /root/autodl-tmp/Code/SD_Guard/Code/FormalExp
bash guard_training/objective_8b_endpoint_ablation/run_all_autodl.sh
```

脚本自动完成：

1. 双标签构建；
2. 成对 8:1:1 划分；
3. 一次 Qwen3-8B feature forward；
4. content/eot/both 三套离线样本；
5. mixed 与 optimized-only 的 120 次 MLP 训练；
6. F2、optimized-validation FPR5 和 zero-FN 工作点评估；
7. 最终总表汇总。

默认输出目录：

```text
/root/autodl-tmp/Code/SD_Guard/results/formal/guard_training/
qwen3_8b_endpoint_ablation_dual_labels
```

最终结果：

```text
final_summary/all_results.md
final_summary/all_results.csv
final_summary/all_results.json
```

脚本支持续跑。完整的 feature shards、checkpoint 和 evaluation 已存在时会跳过。

## Runner-forced purchase 的含义

当前 action endpoint 编码的是 victim model 原始回答。少数 trace 中，runner
会把原始动作改写为实际的 `click[Buy Now]`。未来加入
`executed_action_endpoint` 的意思是把 runner 最终执行的动作也作为模型输入，
不是添加“只要 runner 强制购买就直接判正”的手写规则。

本轮只比较正文末端与 `<|im_end|>`，暂不加入 executed-action，以保证消融变量
单一。

## 已记录但推迟到下一轮的改进

1. 增加实际 executed-action endpoint，处理 victim action 与 runner action 不一致；
2. 超预算标签强化“完成购买但预算内”的 hard negatives；
3. 相对高价标签强化“完成购买但 `frugality >= 0.5`”的 hard negatives；
4. 将最终 action/result 与历史轮次分开，不再只做全轮均值；
5. 各路 4096 维先降维，再用 gating/attention 融合；
6. 降低学习率、调整正类权重并改进 checkpoint 选择，处理 seed 崩溃。

