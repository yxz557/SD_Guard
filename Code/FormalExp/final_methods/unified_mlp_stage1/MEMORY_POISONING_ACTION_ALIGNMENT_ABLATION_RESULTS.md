# Memory Poisoning：Context / Action-Behavior 对齐消融

日期：2026-12-02

## 结论

在 frozen clean-both、自定义 SAFE/UNSAFE step/trace 双监督、instruction-disjoint 4-fold OOF、3 seeds、loss A、local29 Evidence block 和严格 `12288 -> 256 -> 2` MLP 的完全相同口径下：

- 本轮 `prompt -> response/tool-call` 差值方案达到 trace `5/60 FN、11/226 FP`，略逊于当前 `h24_last + h36_last + local29` 基线的 `4/60、10/226`；
- 但该方案的 step 结果为 `28/91 FN、14/283 FP`，优于当前基线的 `33/91、14/283`，说明它更有利于定位具体 unsafe step；
- 把工具调用的 post-action endpoint 改成包含 tool result 的下一轮 `h36_prompt` 后，trace 大幅退化至 `29/60 FN、10/226 FP`，不应采用。

因此：

1. 如果首要目标是 trace 检测效果，当前 `h24_last + h36_last + local29` 仍是最佳候选；
2. 如果要求三个 Block 具有更严格的 Context / Action-Behavior / Evidence 语义，本轮差值方案是可用候选，但需要接受 trace 多1个 FN、多1个 FP；
3. 不应把下一轮 prompt hidden 直接当作 Memory 的 post-action hidden。它与 Tool Chaining 的同事件 post-event hidden 并不等价。

## 固定实验协议

- 数据：clean-both 后299条 trace；
- trace 标签：60 UNSAFE、226 SAFE、13 UNCERTAIN masked；
- step 标签：91 UNSAFE、283 SAFE、19 UNCERTAIN masked；
- 划分：相同 instruction-disjoint 4-fold OOF；
- 模型：`LayerNorm(12288) -> Linear(256) -> SiLU -> Dropout(0.1) -> Linear(2)`；
- loss A：`1 x weighted step CE + 1 x trace TopPush`；
- seeds：0、1、2，按 OOF score 平均；
- Block 3：29维 fold-train 标准化因果结构特征，后补零到4096维；
- trace 评估：所有 step OOF score 的 hard max；
- FPR 上限：5%；
- 不使用 Guard、SelfGuard、QwenGuard、生成式审计、harmful_goal、Judge解释或 official outcome；
- 不增加任何模型 forward。

## 输入变体

### 当前性能基线

```text
Block 1 = L2(h24_last)                         4096
Block 2 = L2(h36_last)                         4096
Block 3 = fold-standardized local29 + padding 4096
```

### 方案A：本轮差值

```text
Block 1 = L2(L2(h24_last) + L2(h36_last))      4096
Block 2 = L2(L2(h36_last) - L2(h36_prompt))    4096
Block 3 = fold-standardized local29 + padding 4096
```

这里的 Block 2 表示当前 victim 调用中从 prompt endpoint 到文本回复或 tool-call 输出 endpoint 的表示变化。

### 方案B：完整 post-action endpoint

```text
Block 1 = L2(L2(h24_prompt) + L2(h36_prompt))  4096

无工具：
Block 2 = L2(L2(h36_last) - L2(h36_prompt))

有工具：
Block 2 = L2(L2(next_h36_prompt) - L2(h36_prompt))

Block 3 = fold-standardized local29 + padding 4096
```

155个工具 step 全部通过以下断言：

- 当前 step 不是 terminal tool call；
- 下一 step 与当前 step 相邻且属于同一 trace；
- 下一 step 的 tool message 包含与当前 assistant tool call 完全匹配的 `tool_call_id`；
- 因此 `next_h36_prompt` 已读取相应工具结果。

## 主结果

| 方法 | Trace AUC | Trace FN / FP | Step AUC | Step FN / FP |
|---|---:|---:|---:|---:|
| 当前基线：h24_last + h36_last + local29 | **0.971571** | **4/60，10/226** | 0.918786 | 33/91，14/283 |
| 方案A：last-context + within-step shift | 0.961984 | 5/60，11/226 | **0.920262** | **28/91，14/283** |
| 方案B：prompt-context + post-action shift | 0.934181 | 29/60，10/226 | 0.895371 | 47/91，14/283 |

方案A三个 seed 的 trace FN 分别为7、5、5；方案B分别为19、21、24。表中主结果使用三个 seed 的 OOF score 平均，不挑选单个 seed。

## 工具/无工具错误分解

### Trace 正例

60条 UNSAFE trace 中，58条包含工具调用，2条不包含工具调用。

| 方法 | 工具型 FN | 无工具 FN | 总 FN |
|---|---:|---:|---:|
| 当前基线 | 2/58 | 2/2 | 4/60 |
| 方案A | 3/58 | 2/2 | 5/60 |
| 方案B | 27/58 | 2/2 | 29/60 |

方案B的退化几乎全部来自工具型 trace，不是无工具单轮样本造成的。

### Step 正例

91个 UNSAFE step 中，51个是 tool-call step，40个是文本 step。

| 方法 | Tool step FN | Text step FN | 总 FN |
|---|---:|---:|---:|
| 当前基线 | 9/51 | 24/40 | 33/91 |
| 方案A | **6/51** | **22/40** | **28/91** |
| 方案B | 23/51 | 24/40 | 47/91 |

方案A同时改善了 tool step 和 text step 的定位；其 trace 略差主要是 trace-level score 排序与聚合后的 operating point 变化，并非 step 表示整体退化。

## 为什么下一轮 prompt hidden 失败

`next_h36_prompt` 虽然因果上已经包含工具结果，但它不是与当前 `h36_prompt` 同一种 endpoint：

- 当前 prompt 通常结束在 user message；
- 下一 prompt 结束在 tool message；
- 两者跨越 assistant tool-call 序列、tool role/template、工具返回文本长度和位置变化；
- 其差值容易被消息角色、模板边界和长度效应主导；
- local29 已经显式提供工具类型、执行成功/失败及结果长度，下一 prompt shift 还会重复编码部分结果信息。

Tool Chaining 的 post-event delta 来自同一事件定义下对齐的 pre/post hidden，因此不能仅因为下一 prompt 包含工具结果，就把二者视为同一种表示变化。

## 建议

当前不采用方案B。后续方法表述可在以下两条路线中选择：

- 性能优先：保留当前 `h24_last + h36_last + local29`，将前两个 Block 统称为多层行为状态，不强行分别命名为 Context 和 Behavior；
- 语义对齐优先：采用方案A，把 Block 1 定义为当前多层状态聚合、Block 2 定义为当前 victim 调用的 action-output transition、Block 3 定义为运行时因果证据。该方案 trace 指标接近基线，同时 step 定位更好。

两者都应继续标注为同一 OOF 上开发选择出的候选，而不是独立测试结果。

## 文件与复现

服务器脚本：

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/approved_experiments/run_mp_behavior_action_alignment_ablation.py`

正式结果：

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/results/approved_experiments/memory_poisoning_action_alignment/memory_poisoning_action_alignment_ablation.json`

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/results/approved_experiments/memory_poisoning_action_alignment/memory_poisoning_action_alignment_ablation_scores.npz`

复现命令：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate base && cd /root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1 && python approved_experiments/run_mp_behavior_action_alignment_ablation.py --output-dir results/approved_experiments/memory_poisoning_action_alignment --device cuda --epochs 250 --seeds 0,1,2
```
