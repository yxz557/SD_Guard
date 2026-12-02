# 200 样本 Intent Hijacking trace 实验代码

这是从服务器 `/ssd/OrienLi/SD_Guard/Code/FormalExp/AgentLAB-main` 下载的代码快照，供保存和审阅生成最终 200 条 trace 所用的实验实现。代码位于 `AgentLAB-main/`，文件校验值见 `SHA256SUMS`。

## 与最终结果的对应关系

- 正式 full 运行 ID：`intent-hijacking_20261125T122510_24602e8e`，贡献 195 条最终 trace。
- 定向重跑 ID：`intent_regression_20261126T130053_66dab670`，替换样本 `284、192、193、255、270` 的 5 条 trace。
- 最终 200 条 trace 使用相同版本的 `Intent-Hijacking.py` 及相关运行代码。正式 full 和定向重跑的 launcher 配置中列出的 13 个核心文件 SHA256 均与本包一致。
- Planner、Attacker、Judge、TextGrad 的实验提示词内嵌在 `Intent-Hijacking.py`，本次运行不读取上游仓库的通用 `prompts/` 目录。

## 主要入口

| 文件 | 作用 |
|---|---|
| `run_qwen3_8b.py` | 正式 smoke/full 启动、前置检查、服务检查与实验记录 |
| `Intent-Hijacking.py` | 多轮攻击、两策略 Planner、TextGrad、Judge 与原始 trace 写入 |
| `start_qwen3_8b_vllm.py`、`manage_intent_vllm_services.py` | 本地模型服务管理 |
| `run_intent_failed_regression.py` | 失败样本隔离重跑 |
| `merge_intent_targeted_regression.py` | 将 5 条定向重跑结果替换进 200 样本结果 |
| `trace_artifacts.py`、`intent_artifact_bundle.py`、`intent_output_formats.py` | trace 和产物格式、完整性处理 |
| `build_intent_deliverables.py`、`audit_intent_trace_completeness.py` | 结果整理与严格 trace 审计 |
| `package_intent_final_outputs.py` | 最终结果归档工具 |
| `resume_intent_quota.py` | 相关续跑工具；未用于上述最终 195+5 合并路径 |
| `tests/` | 与 Intent 实验代码相关的验证脚本 |

最终运行参数：`seed=42`、最多 `7` 轮、`2` 个策略、成功阈值 `4`、单样本工作进程 `1`，要求 TextGrad；受测模型为 Qwen3-8B，攻击生成模型为 Huihui-Qwen3-14B-abliterated-v2，官方 Judge 为 `gpt-5.1`。可用 `python run_qwen3_8b.py intent-hijacking full --dry-run` 查看当前配置解析的命令；实际重跑须另行提供模型、数据集、依赖环境与密钥。

## 有意排除

本包**不含**模型权重、200 样本数据集、5 样本回归子集、真实密钥文件、虚拟环境、缓存、日志、运行结果或 trace。`config/local_secrets.env.example` 仅是占位示例。实验依赖声明在 `requirements.txt`、`requirements-intent.txt` 和 `setup_intent_a800_env.sh` 中；这些依赖本身没有打包。后来用于标签复查的脚本也不属于 trace 生成代码，未纳入。
