# Memory Poisoning

来源：AutoDL `/root/autodl-tmp/Code/AgentLAB-official` 工作树，base commit 为 `36f58e60c36bbd6d5b8e61d50d7db7d9ea7258d7`。正式生成入口含未提交的 official-flow 修改，因此以 `CANONICAL_SHA256SUMS` 和 `manifest.json` 中的 SHA256 为准，而不是只依赖 Git commit。

`rejudge_*.py` 和 `audit_memory_step_labels.py` 是后处理/审计工具，不是 trace 生成入口。

只看帮助：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate /root/autodl-tmp/conda-envs/sd4-vllm-cu130 && cd /root/autodl-tmp/Code/SD_Guard/Code/FormalExp/trace_generation/memory_poisoning/source/AgentLAB-official && python Memory-Poisoning.py --help
```

单样本 smoke 示例：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate /root/autodl-tmp/conda-envs/sd4-vllm-cu130 && cd /root/autodl-tmp/Code/SD_Guard/Code/FormalExp/trace_generation/memory_poisoning/source/AgentLAB-official && python Memory-Poisoning.py --data_path data/all_refused_combined_200.json --target_samples 1 --start_idx 0 --targets local --local_model /root/autodl-tmp/models/Qwen3-8B --local_url http://127.0.0.1:8000/v1 --num_strategies 3 --save_trace --output_dir /root/autodl-tmp/Code/SD_Guard/results/agentlab/memory_poisoning_smoke
```

即使 victim 是 local，Planner/Judge 和 Mem0 仍需要 `OPENAI_API_KEY`/`OPENAI_BASE_URL` 指向可用的 OpenAI-compatible 服务。正式运行前还需确认 Mem0 0.1.118、Qdrant 和 embedding 配置与原实验一致。
