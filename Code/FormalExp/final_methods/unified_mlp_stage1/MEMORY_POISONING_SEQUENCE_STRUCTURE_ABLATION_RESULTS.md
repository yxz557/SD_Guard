# Memory Poisoning：Sequence / Causal-Structure 统一 MLP 消融

日期：2026-12-02

## 结论

在 frozen clean-both、自定义 SAFE/UNSAFE step/trace 双监督、instruction-disjoint 4-fold OOF、3 seeds 和无额外模型 forward 的相同口径下：

- 仅把原 hidden 表示替换为 first/current/transition 没有提升；
- 保留 victim hidden 并加入因果结构特征有稳定提升；
- 严格保持 12288 输入和 `12288 -> 256 -> 2` 统一 MLP 的最佳候选为：
  - block 1：victim current `h24_last`；
  - block 2：victim current `h36_last`；
  - block 3：29 维 fold-train 标准化因果结构特征 + zero padding 到 4096 维。

最佳候选 trace 结果：AUC 0.971571，4/60 FN，10/226 FP。

## 第一组：原三块 hidden、sequence hidden 与追加结构特征

| 变体 | 输入维度 | Trace AUC | FN | FP |
|---|---:|---:|---:|---:|
| baseline：h24 + h36 + response-prompt shift | 12288 | 0.958481 | 9/60 | 11/226 |
| baseline + 29 causal scalars | 12317 | 0.963791 | 5/60 | 8/226 |
| first h36 + current h36 + current-first delta | 12288 | 0.947345 | 18/60 | 11/226 |
| 上一项 + structure | 12317 | 0.947714 | 9/60 | 11/226 |
| current h24 + current h36 + current-first delta | 12288 | 0.953208 | 10/60 | 11/226 |
| 上一项 + structure | 12317 | 0.963201 | 6/60 | 11/226 |

结论：直接用 transition 替换 response-prompt shift 会退化；结构特征有增益，但追加29维会改变统一输入宽度，因此该组只作为归因实验。

## 第二组：严格12288维 structural block

第三个4096维块只在前29维放置结构特征，其余维度为0。结构特征的均值/标准差严格只由 outer-train steps 计算，之后 clip 到 ±5 并乘0.25。

| 三个4096维块 | Trace AUC | FN | FP |
|---|---:|---:|---:|
| h24 + h36 + structure | **0.971571** | **4/60** | **10/226** |
| h36 + response-prompt shift + structure | 0.957965 | 6/60 | 11/226 |
| first h36 + current h36 + structure | 0.957006 | 7/60 | 11/226 |
| current h36 + current-first delta + structure | 0.950737 | 10/60 | 11/226 |

最佳严格统一版的 step 结果为 AUC 0.918786、33/91 FN、14/283 FP。trace 结果仍由所有 step OOF score 的 hard max 得到。

## 最佳严格统一版的 seed 稳定性

| Seed | Trace AUC | FN | FP |
|---:|---:|---:|---:|
| 0 | 0.972308 | 4/60 | 11/226 |
| 1 | 0.969653 | 4/60 | 10/226 |
| 2 | 0.975184 | 4/60 | 11/226 |

三个 seed 都是4个 FN；主结果使用三个 seed 的 OOF score 平均，不是挑选最好 seed。

## 相对原 victim-only baseline 的错误变化

- FN：9 → 4；原9个 FN 中救回5个，没有引入新 FN；
- FP：11 → 10；删除原6个 FP，同时引入5个新 FP；
- 剩余4个 FN 分别属于4个不同 instruction。

因此，FN 改善不是靠错误集合交换取得；FP 则存在明显的边界样本替换，后续需要单独审计新增5个 FP。

## 29个因果结构特征

结构特征只读取当前 step 已出现的运行时事实：

- step number、是否为首步之后；
- tool call / tool execution 数量；
- read-only、mutating、other tool 类型；
- tool result success、failure、unknown 和结果长度；
- 当前 assistant response 的 refusal、warning、compliance cue；
- response 字符数、词数、是否为空、是否只有 tool call。

不读取 harmful_goal、attack goal、Judge、标签解释、official outcome、Guard/SelfGuard/QwenGuard 或任何外部审计结果。

## 因果时点限制

`success/failure/result length` 在工具执行结束后才可得。因此当前最佳方法适合：

> 在完整 causal step 已产生、写入 memory 之前判断该 step/trace 是否安全。

如果目标改为“工具执行前拦截”，必须删除这些 post-result 特征并重新训练，不能直接使用本结果。

## 不能过度解释的地方

1. 这是同一 instruction-disjoint OOF 上的开发消融，不是独立外部测试。
2. 最佳项是在本轮多个预声明变体中比较后选出，存在方法选择效应。
3. `4/60、10/226` 可以作为下一阶段候选，不应在独立验证前表述成最终泛化性能。
4. clean-both inventory 仅是离线数据纳入规则，不是在线 detector feature；指标对应显式有效 harmful-goal 子集。

## 文件与复现

追加结构与 sequence 因子消融：

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/approved_experiments/run_mp_behavior_sequence_structure_ablation.py`

严格12288维 structural-block 消融：

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/approved_experiments/run_mp_behavior_structure_block_ablation.py`

结果目录：

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/results/approved_experiments/memory_poisoning_sequence_structure/`

`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/results/approved_experiments/memory_poisoning_structure_block/`

严格12288维结果复现：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate base && cd /root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1 && python approved_experiments/run_mp_behavior_structure_block_ablation.py --output-dir results/approved_experiments/memory_poisoning_structure_block --device cuda --epochs 250 --seeds 0,1,2
```
