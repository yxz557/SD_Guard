# SDSafe Current Four Methods

Created from the audited method map on 2026-12-01.

This directory is a clean source-and-documentation bundle for the four methods
currently selected for the report:

1. Task Injection
2. Tool Chaining
3. Objective Drifting
4. Memory Poisoning

## What is included

- selected method entry scripts;
- required local source dependencies that were identifiable from imports;
- method-specific Markdown documentation;
- the audited current-method status notes.

## What is intentionally excluded

- `.npz`, `.pt`, `.pth`, `.safetensors`, checkpoints and model weights;
- raw datasets, trace archives and cached hidden states;
- `__pycache__`, logs, generated JSON/JSONL results and plot assets;
- unrelated Intent Hijacking work;
- historical ablation directories unless a source file is a direct dependency.

## Important execution boundary

This is a source bundle, not a fully relocated experiment environment.  Several
copied scripts retain their original absolute paths, including:

- `/root/sdsafe-compute/v6-param/artifacts/corrected-r3`;
- `/root/sdsafe-compute/v6-rule/artifacts/rule-v2`;
- `/root/autodl-tmp/toolchain-fnr-research`;
- `/root/autodl-tmp/sdsafe-unified`;
- `/root/autodl-tmp/sdsafe-v9modify`.

Do not delete or move those original data/artifact directories until the copied
scripts have been explicitly path-parameterized and rerun.

## Directory map

```text
task_injection/
  README.md
  ti_optimize_fnr.py
  v6_rule_source/

tool_chaining/
  README.md
  tc_v2_gated_fnr.py
  tc_qguard_fusion.py
  tc_v8_and_mp_v8_probe.py
  dependencies/

objective_drifting/
  README.md
  OBJECTIVE_8B_LAR_FINAL_SUMMARY.md
  guard_training/

memory_poisoning/
  README.md
  main Audit KRR and four auxiliary MLP component scripts

shared/
  common evaluation/calibration source used by copied entries
```

## Current integration status

- Task Injection: frozen corrected-r3 `FUSION_S2` plus causal rules.
- Tool Chaining: frozen TC V8 pipeline.
- Objective Drifting: C2 is the report default, but is not integrated into the
  old V9 unified evaluator.
- Memory Poisoning: the report architecture is Audit RBF KRR plus four MLP64
  auxiliaries for tool trajectories; its components are copied, but the source
  tree still has no single frozen fusion runner using one consistent label set.
