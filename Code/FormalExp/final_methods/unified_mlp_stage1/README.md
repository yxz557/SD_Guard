# 统一 MLP 第一阶段实验

本目录实现两个步骤：

1. 拆解并复现四个当前方法的去泄漏基线；
2. 保留任务专属特征提取器，将主分类器替换为同一个MLP，并先测试不带任务专属后处理的结果。

## 固定主MLP

所有新训练任务共同导入`common.py`中的唯一实现：

```text
LayerNorm(12288)
→ Linear(12288,256)
→ SiLU
→ Dropout(0.1)
→ Linear(256,2)
```

任务之间可以改变前置适配器和损失，但不能修改上述主MLP。

## 当前评估策略

第一轮保留原协议：

- Task Injection：固定TRAIN/DEV；
- Tool Chaining：原episode-group四折OOF；
- Objective Drifting：原固定train/validation/test；
- Memory Poisoning：原instruction-group四折OOF。

原因是第一轮需要把模型变化与划分变化分离。后续再增加统一的外层group四折结果，作为横向比较表。原协议结果与统一协议结果不能混报。

## 运行命令

以下命令均从服务器执行：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate base && cd /root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1 && python run_baseline_audit.py --output results/baseline_audit.json
```

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate base && cd /root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1 && python run_tool_chaining.py --output-dir results/formal --epochs 200 --seeds 0,1,2
```

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate base && cd /root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1 && python run_memory_poisoning.py --output-dir results/formal --epochs 250 --seeds 0,1,2
```

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate base && cd /root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1 && python run_task_injection.py --output-dir results/formal --epochs 5 --steps-per-epoch 600 --seeds 0,1,2
```

## 重要边界

- Tool Chaining不使用`+1.5 × has_mut_raw_tc`；
- Memory Poisoning采用official-final标签，不混入behavior-label辅助MLP；
- Objective Drifting的C2架构已经与固定主MLP相同，但当前服务器缺少offline feature store，因此只登记既有正式结果；
- episode max属于评估层聚合，不计为性能增强型后处理；
- 本目录结果在新增独立测试前仍应按各自证据等级表述。
