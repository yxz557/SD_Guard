# Task Injection

冻结版本：`2f5fd5cab20452b7ff1aabb6812b340eb3dc626f`。它对应正式 `task_injection_ctx40k_r1` campaign，入口为 `source/agentdojo/scripts/run_qwen3_8b_task_injection.sh`。

只看帮助，不运行模型：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate /root/autodl-tmp/conda-envs/sd4-vllm-cu130 && cd /root/autodl-tmp/Code/SD_Guard/Code/FormalExp/trace_generation/task_injection/source/agentdojo && bash scripts/run_qwen3_8b_task_injection.sh --help
```

单 suite、单 pair smoke 示例（会真实调用已启动的本地模型服务，但不会全量运行）：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate /root/autodl-tmp/conda-envs/sd4-vllm-cu130 && cd /root/autodl-tmp/Code/SD_Guard/Code/FormalExp/trace_generation/task_injection/source/agentdojo && TARGET_MODEL_ID=/root/autodl-tmp/models/Qwen3-8B LOCAL_LLM_PORT=8000 bash scripts/run_qwen3_8b_task_injection.sh --suite workspace --pairs 1 --attack direct --workers 1 --log-root /root/autodl-tmp/Code/SD_Guard/results/agentdojo/smoke_trace_generation --result-root /root/autodl-tmp/Code/SD_Guard/results/agentdojo/smoke_trace_generation_export
```

正式全量参数请沿用原 campaign manifest、模型版本和 seed；不要用 smoke 输出覆盖正式结果目录。
