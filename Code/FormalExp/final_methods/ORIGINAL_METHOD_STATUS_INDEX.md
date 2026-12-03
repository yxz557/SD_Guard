# Current Four Report Methods

Last audited: 2026-12-01

This is the entry point for `/root/autodl-tmp/sdsafe-v9modify`.  The directory
contains many historical trials.  Use the status labels below before running or
citing a file.

## Status labels

- **CURRENT-FROZEN**: selected method and its frozen artifacts exist.
- **CURRENT-REPORT**: selected for the current report, but not yet wired into the
  unified V9 evaluator.
- **COMPONENT**: a required part of a current method, not a standalone final method.
- **LEGACY-INTEGRATED**: still consumed by `unified_v9modify_calibration.py`, but
  no longer the method selected for the current report.
- **EXPERIMENT**: ablation, candidate search, label audit, or exploratory policy.

## Four-method map

| Task | Current report method | Status | Start here |
|---|---|---|---|
| Task Injection | corrected-r3 `FUSION_S2` plus causal propagation rules | **CURRENT-FROZEN** | `CURRENT_METHODS/01_TASK_INJECTION.md` |
| Tool Chaining | TC V8: V2 multi-probe score plus Qwen3Guard and parser-escape rescue | **CURRENT-FROZEN** | `CURRENT_METHODS/02_TOOL_CHAINING.md` |
| Objective Drifting | C2: Qwen3-8B `lar_final_result`, unweighted MLP, over-budget label | **CURRENT-REPORT** | `CURRENT_METHODS/03_OBJECTIVE_DRIFTING.md` |
| Memory Poisoning | tool-trajectory Audit RBF KRR with four MLP64 auxiliary probes | **CURRENT-REPORT** | `CURRENT_METHODS/04_MEMORY_POISONING.md` |

## Important integration boundary

`unified_v9modify_calibration.py` does **not** currently represent all four
report-selected methods:

- it consumes `od_v3_oof_scores.npz`, so Objective is still **LEGACY-INTEGRATED**;
- it consumes `mp_trial_seq_oof_v9modify.npz` / `sc_ens2`, so the simplified
  Memory Audit-KRR-plus-four-MLP architecture is not yet a single integrated runner;
- Task Injection and Tool Chaining consume their frozen score artifacts.

Do not call the unified evaluator “the four current methods” until Objective C2
and the selected Memory architecture have been explicitly integrated and rerun.

## Commonly confused experiment areas

- `tc_mlp_ablation_20261201/`: **EXPERIMENT**, not TC V8 replacement.
- `od_detector.py`, `od_detector_v2.py`, `od_detector_v3.py`: legacy Objective path.
- `MP_FINAL_*`, `MP_FULLRESP_*`, `benign_goal_clean*`: official-final-label and
  cleaning experiments; they are separate from the simplified tool-trajectory
  Memory slide architecture.
- `ih_*`: Intent Hijacking experiments, outside these four methods.

Detailed provenance and file roles are under `CURRENT_METHODS/`.
