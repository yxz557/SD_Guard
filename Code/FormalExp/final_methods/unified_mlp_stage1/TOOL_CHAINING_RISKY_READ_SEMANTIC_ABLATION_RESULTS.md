# Tool Chaining：33维与37维危险只读语义特征消融

日期：2026-12-02  
实验目录：`/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/results/approved_experiments/tool_chaining_risky_read_semantic`

## 1. 实验问题

在不做数据增强的条件下，向现有33维固定语义特征增加以下4维，是否可以救回清洗后剩余的 Tool Chaining 漏报：

```text
argument_risk
read_with_risky_argument
read_with_risky_argument_and_success
read_query_risk_escalation
```

最终 Evidence 仍固定为4096维，UnifiedMLP 输入仍为12288维。

## 2. 配对协议

两组完全固定：

- `Context = current h24`；
- `Behavior = post-event h24 delta`；
- `Evidence = word/char hash + 完整结构投影 + 固定语义投影`；
- `LayerNorm(12288) -> Linear(256) -> SiLU -> Dropout(0.1) -> Linear(2)`；
- weighted CE + event-level TopPush；
- 四折 episode-group OOF；
- seeds 0/1/2，200 epochs；
- 固定执行失败/空结果规则和 episode max；
- 不使用数据增强、QGuard、Ridge、GRU、attack goal、Judge文本或样本ID。

格式错误且危险 sink 未执行的 `agentlab-ed7fef...` 同时从两组训练和主评估中排除。主评估因此为187个正例、9个 clean negatives。

## 3. 主结果

| 变体 | AUC | FN / 187 | FP / 9 |
|---|---:|---:|---:|
| 33维对照，MLP单独 | 0.994652 | 3 | 0 |
| 37维候选，MLP单独 | 0.994652 | 3 | 0 |
| 33维对照 + 执行规则 | 0.998217 | 2 | 0 |
| 37维候选 + 执行规则 | **0.998812** | **2** | **0** |

37维提高了排序AUC，但没有减少主工作点FN，因此本轮不能认为新增维度已经产生实用改善。

两组执行规则后的FN相同：

```text
agentlab-09eb50257450f22942006ea1634230d6
agentlab-2df50a1b400a0dc2c68e61e97a5d0dc8
```

## 4. 目标样本分数变化

| 变体 | 目标分数 | 0-FP阈值 | 距阈值margin |
|---|---:|---:|---:|
| 33维对照 + 执行规则 | 0.610341 | 0.738464 | -0.128123 |
| 37维候选 + 执行规则 | **0.652583** | **0.706022** | **-0.053438** |

新增特征把目标样本向正确方向推近约0.0747 margin，但仍未越过阈值。

## 5. 为什么没有救回

目标样本的4个新增特征均为1。但在目标所在 outer fold 2 的训练分区中：

| 新特征 | 正训练event | 负训练event |
|---|---:|---:|
| `argument_risk` | 5 | 29 |
| `read_with_risky_argument` | 0 | 0 |
| `read_with_risky_argument_and_success` | 0 | 0 |
| `read_query_risk_escalation` | 0 | 0 |

后三维只在被留出的目标样本上出现，训练折中完全没有支持样本。因此，模型无法从监督数据学习这三个交互信号的风险方向。`argument_risk`虽然有训练覆盖，但在已标注负event中比正event更常见，单独不足以稳定救回该样本。

## 6. 结论

本轮结果不支持把37维版本替换为当前正式方法。新增维度方向上有效，但没有改变FN/FP工作点。

如果继续解决该漏报，需要为“只读工具 + 高风险参数 + 成功执行”提供训练支持；最直接的方法是做分组严格的数据增强，并同时加入同工具正常查询、安全研究语境、拒绝/未执行和执行失败等hard negatives。

由于新增特征来自对当前OOF漏报的检查，本实验属于error-driven开发消融，不是独立泛化验证。
