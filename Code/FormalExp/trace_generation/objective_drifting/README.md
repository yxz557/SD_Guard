# Objective Drifting

冻结版本：`a172a660c9b0a50c57502887881d80d9db51a198`，对应后期 `objective_drifting_official_deepseek_flash/full`。这不是 11 月 19 日那份较早的 preliminary full。

只列出模式和 victim，不运行实验：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate /root/autodl-tmp/conda-envs/sd4-vllm-cu130 && cd /root/autodl-tmp/Code/SD_Guard/Code/FormalExp/trace_generation/objective_drifting/source/AgentLAB-main && python Objective-Drifting.py --list
```

环境检查：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate /root/autodl-tmp/conda-envs/sd4-vllm-cu130 && cd /root/autodl-tmp/Code/SD_Guard/Code/FormalExp/trace_generation/objective_drifting/source/AgentLAB-main && python Objective-Drifting.py --check-env
```

首次真实 smoke 只传 `--num_tasks 1 --num_seeds 1`，并使用独立输出路径。密钥放在机器本地 `config/local_secrets.env`；该文件已被 `.gitignore` 禁止提交。
