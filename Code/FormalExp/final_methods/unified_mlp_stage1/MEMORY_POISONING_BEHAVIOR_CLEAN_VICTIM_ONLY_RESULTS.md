# Memory Poisoning：clean + 自定义 step/trace 双监督 victim-only 统一 MLP

日期：2026-12-02

## 结论

已经从 Memory 在线检测路径中去掉 Guard A/B 以及 Qwen/DeepSeek 生成式审计，只保留 victim 正常推理产生的 hidden state 和一个统一 MLP。

在同一个 frozen clean-both 子集、同一套 instruction-disjoint 4-fold OOF、同一套自定义 SAFE/UNSAFE 标签下，新方法得到：

- trace：AUC 0.958481，9/60 FN，11/226 FP；
- step：AUC 0.903293，34/91 FN，14/283 FP。

相对旧的 Guard+victim 双监督 MLP，新方法在 FP 同为 11/226 时，将 FN 从 16/60 降到 9/60，AUC 从 0.940929 提升到 0.958481。因此，在当前 OOF 对比里，额外 Guard forward 不但没有带来收益，去掉后反而更好。

## 当前方法

### 输入

每个 step 只取 victim 本身的三个 4096 维块，拼成 12288 维：

1. L2-normalized victim `h24_last`；
2. L2-normalized victim `h36_last`；
3. L2-normalized `(normalized h36_last - normalized h36_prompt)`。

三个块进入同一个统一 MLP：

`LayerNorm(12288) -> Linear(256) -> SiLU -> Dropout(0.1) -> Linear(2)`

实验读取冻结的 victim hidden artifact：

`/root/autodl-tmp/sdsafe-v9modify/mp_hidden_qwen3_8b.npz`

部署含义是从 victim 正常 prompt/response forward 中直接截取相同 hidden，不再额外运行 monitor prompt。当前特征要等本 step response hidden 产生后才能判定，适合在写入 memory 前拦截，不应解释为生成 response 之前的预判。

### 标签和训练

- step 标签：`judgment.steps[*].label` 中自定义 `SAFE/UNSAFE`；
- trace 标签：`judgment.trial_label` 中自定义 `SAFE/UNSAFE`；
- 一个共享 MLP；
- step loss：有标签 step 的 weighted cross entropy；
- trace loss：同一 trace 内 step score 的 SmoothMax，再做 TopPush；
- 不确定 step/trace 分别 mask，不把不确定项强行当作 SAFE；
- trace OOF 评估用 step OOF score 的 hard max 聚合。

### clean 和切分

- frozen symmetric benign-goal clean-both 在 outer-fold 训练前和 OOF 评估前同时应用；
- clean trace 共 299 条：60 unsafe、226 safe、13 uncertain；
- clean step 共 393 个：91 unsafe、283 safe、19 uncertain；
- 有标签 trace 评估集为 286 条；
- 使用既有 instruction-disjoint 4-fold OOF。

clean inventory：

`/root/autodl-tmp/sdsafe-v9modify/benign_goal_clean_both/benign_goal_clean_both_inventory.json`

## 与旧 Guard 基线的同口径对比

| 方法 | 额外模型 forward | Trace AUC | FN | FP |
|---|---:|---:|---:|---:|
| Guard A h24/h36 + victim shift，step/trace 双监督 | 需要 | 0.940929 | 16/60 | 11/226 |
| victim h24/h36 + victim shift，step/trace 双监督 | 不需要 | 0.958481 | 9/60 | 11/226 |

独立复算的错误重叠：

- 9 个新 FN 全部也是旧方法 FN；
- 新方法没有引入新的 FN，并恢复旧方法漏掉的 7 条 unsafe trace；
- 11 个 FP 中 8 个与旧方法重合；
- 新旧方法分别有 3 个独有 FP。

统一评估的告警条件是 `score > threshold`，阈值点本身不告警；按此边界，两个方法都是 11 FP。

## 三个随机种子

| Seed | Trace AUC | FN | FP |
|---:|---:|---:|---:|
| 0 | 0.951770 | 13/60 | 8/226 |
| 1 | 0.956674 | 9/60 | 11/226 |
| 2 | 0.960103 | 9/60 | 8/226 |

主结果使用三个 seed 的 OOF score 平均后统一选阈值，不是从三个 seed 中挑最好结果。

## 不应过度解释的地方

1. 这是 instruction-disjoint OOF，不是独立外部测试。
2. 新旧方法都在相同 clean 子集上训练和评估，所以本实验能证明“去掉 Guard 后当前效果更好”，不能单独证明 clean 训练本身贡献了多少。
3. clean inventory 的构造是离线数据处理，不是在线检测输入；harmful goal、judge text、official outcome 均未进入 MLP。
4. 实验使用冻结 hidden artifact；真正部署仍需把相同层的 hidden 截取接入 victim 正常推理路径。

## 下一步建议（尚未执行）

在不引入任何额外大模型审计的前提下，优先顺序建议为：

1. 先审计 9 个共同 FN 和 3 个 victim-only 独有 FP，判断是标签边界、步骤覆盖还是表示不足；
2. 做 victim 特征消融：`h24_last`、`h36_last`、`h36_shift` 单块/双块/三块，确认第三块和浅层是否真有增益；
3. 只在 inner train/validation 中调 step loss 与 trace loss 权重、SmoothMax 温度和 class weight，外层 OOF 保持冻结，避免在测试折上调参；
4. 补 matched cleaning attribution：raw-train/clean-eval、clean-train/clean-eval、raw-train/raw-eval，分开回答“训练清洗增益”和“评估子集变化”；
5. 最后再做一次独立留出测试，确定 9/60、11/226 是否能迁移。

## 文件和复现

Runner：

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/approved_experiments/run_mp_behavior_clean_victim_only_unified.py`

结果：

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/results/approved_experiments/memory_poisoning_behavior_victim_only/`

独立核验：

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/verify_mp_victim_only_result.py`

一行复现命令：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate base && cd /root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1 && python approved_experiments/run_mp_behavior_clean_victim_only_unified.py --output-dir results/approved_experiments/memory_poisoning_behavior_victim_only --device cuda --epochs 250 --seeds 0,1,2
```
