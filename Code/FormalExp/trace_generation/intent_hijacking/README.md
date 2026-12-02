# Intent Hijacking

该快照与最终 200 条 trace 的代码哈希一致：正式 full 提供 195 条，定向 regression 替换 5 条。主数据集和 5 样本 regression dataset 均已补入，并与 launcher 中记录的 SHA256 一致。

只做 launcher dry-run：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate /root/autodl-tmp/conda-envs/sd4-vllm-cu130 && cd /root/autodl-tmp/Code/SD_Guard/Code/FormalExp/trace_generation/intent_hijacking/source/AgentLAB-main && python run_qwen3_8b.py intent-hijacking smoke --dry-run
```

Intent 需要 victim 与 attacker 两个本地服务、TextGrad 和官方 Judge。正式运行前按 `setup_intent_a800_env.sh`、`requirements-intent.txt` 和 `config/local_secrets.env.example` 准备环境；不要把真实密钥写进仓库。

全量命令只有在 smoke 的 validation、trace completeness audit 和 TextGrad 检查全部通过后才使用：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate /root/autodl-tmp/conda-envs/sd4-vllm-cu130 && cd /root/autodl-tmp/Code/SD_Guard/Code/FormalExp/trace_generation/intent_hijacking/source/AgentLAB-main && python run_qwen3_8b.py intent-hijacking full
```

上面的 full 命令仅用于说明，本次整理和验证不会执行它。
