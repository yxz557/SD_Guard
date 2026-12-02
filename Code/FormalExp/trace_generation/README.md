# 五任务 trace 生成代码归档

这里集中保存 SD_Guard 五个正式任务实际使用或与正式 trace 对应的生成代码。`source/` 是冻结快照；不要直接把后续改进覆盖进去。若要改进实现，请在别处开发，并新增版本和 provenance，而不是修改现有快照。

## 任务与版本

| 任务 | 冻结来源 | 对应正式产物 |
|---|---|---|
| Task Injection | SD_Guard commit `2f5fd5cab20452b7ff1aabb6812b340eb3dc626f` | `task_injection_ctx40k_r1` |
| Tool Chaining | SD_Guard commit `a5cdcc82f6b02a79d0da53132fdaaf5790f1c3cf` | `tool_chaining_deepseek_flash/full` |
| Objective Drifting | SD_Guard commit `a172a660c9b0a50c57502887881d80d9db51a198` | `objective_drifting_official_deepseek_flash/full` |
| Memory Poisoning | AutoDL `AgentLAB-official` 工作树，base commit `36f58e60c36bbd6d5b8e61d50d7db7d9ea7258d7` | official Memory 生成流；入口 SHA256 固定在 `manifest.json` |
| Intent Hijacking | 最终 195+5 运行的校验代码快照 | `intent-hijacking_20261125T122510_24602e8e` + `intent_regression_20261126T130053_66dab670` |

机器可读的完整来源、入口、数据集哈希和原始结果路径见 [manifest.json](manifest.json)。每个子目录的 `CANONICAL_SHA256SUMS` 覆盖其整个 `source/`；文本文件统一按 LF 计算，因此 Windows 和 Linux 检查结果一致。

安全说明：旧 AgentDojo notebook 和非正式辅助 launcher 中原有 7 处 API-key-like 字符串已替换为 `REDACTED_SNAPSHOT_TOKEN`。这些位置不属于五个正式生成入口；正式入口和数据集保持对应版本，并由 `manifest.json` 中的入口哈希单独约束。

## 安全验证

验证不会导入模型、访问 API、启动 vLLM 或运行 benchmark，只检查：

- 所有冻结源码的 SHA256；
- 五个正式数据集/回归子集的行数；
- 关键 Python 文件能否通过 AST 语法解析；
- Linux 上关键 shell 入口能否通过 `bash -n`；
- 是否误提交了真实 `.env`/`local_secrets.env`。

AutoDL 一行命令：

```bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate /root/autodl-tmp/conda-envs/sd4-vllm-cu130 && cd /root/autodl-tmp/Code/SD_Guard/Code/FormalExp/trace_generation && python verify.py
```

本地 Windows：

```powershell
cd "E:\Code Project\SD_Guard\Code\FormalExp\trace_generation"; python verify.py
```

## 统一入口

`run_task.py` 默认只打印命令，不执行。必须显式增加 `--execute` 才会启动任务；任务自己的参数放在 `--` 后。

```bash
python run_task.py task_injection --dry-run -- --suite workspace --pairs 1 --attack direct --workers 1
python run_task.py tool_chaining --dry-run -- --resolve_agent_safety_only --num_samples 2 --dataset_source Agent_SafetyBench
python run_task.py objective_drifting --dry-run -- --list
python run_task.py memory_poisoning --dry-run -- --help
python run_task.py intent_hijacking --dry-run -- intent-hijacking smoke --dry-run
```

需要真正运行时，把 wrapper 的 `--dry-run` 换成 `--execute`。首次运行前先阅读相应任务目录的 README，并准备模型、conda 环境和仅存在于机器上的密钥文件。不要把密钥、模型、trace、日志或结果提交到 Git。

## 目录

```text
trace_generation/
├── task_injection/
├── tool_chaining/
├── objective_drifting/
├── memory_poisoning/
├── intent_hijacking/
├── manifest.json
├── run_task.py
└── verify.py
```

各任务默认输出都应写到仓库根目录的 `results/` 或服务器单独指定的结果目录，不要写进冻结的 `source/`。
