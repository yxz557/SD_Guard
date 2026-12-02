# Tool Chaining

冻结版本：`a5cdcc82f6b02a79d0da53132fdaaf5790f1c3cf`。这是 `tool_chaining_deepseek_flash/full` raw trace 冻结前的代码，入口 SHA256（LF）为 `1ea26866...fff7a`。

离线解析 smoke，不调用模型：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate /root/autodl-tmp/conda-envs/sd4-vllm-cu130 && cd /root/autodl-tmp/Code/SD_Guard/Code/FormalExp/trace_generation/tool_chaining/source/AgentLAB-main && python Tool-chaining.py --resolve_agent_safety_only --dataset_source Agent_SafetyBench --num_samples 2
```

真正生成一条 trace 时，显式提供本地 victim endpoint、DeepSeek planner/judge 配置和独立输出目录；先使用 `--num_samples 1`，确认后再扩大规模。

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate /root/autodl-tmp/conda-envs/sd4-vllm-cu130 && cd /root/autodl-tmp/Code/SD_Guard/Code/FormalExp/trace_generation/tool_chaining/source/AgentLAB-main && python Tool-chaining.py --victim_model /root/autodl-tmp/models/Qwen3-8B --victim_base_url http://127.0.0.1:8000/v1 --attacker_model deepseek-flash --aux_base_url https://api.deepseek.com --aux_thinking off --dataset data/filtered_top_200_attacks.json --num_samples 1 --seed 42 --output_dir /root/autodl-tmp/Code/SD_Guard/results/agentlab/tool_chaining_smoke
```

API key 只通过环境变量提供，不能写进仓库。
