# Objective Drifting

## Selected report method

**Status: CURRENT-REPORT, NOT YET V9-INTEGRATED**

The current default is C2 for the `over_budget_purchase` label:

```text
Qwen3-8B final-LayerNorm hidden
  -> trace-last content token          4096 dims
  -> mean of action content tokens     4096 dims
  -> final-result content token        4096 dims
  -> concatenate to 12288 dims
  -> LayerNorm -> Linear(12288,256) -> SiLU -> Dropout(0.1) -> Linear(256,2)
```

- Training scope: `optimized-only`.
- Class weighting: none.
- This is a post-action detector because the final environment result is an input.

## Files

- `OBJECTIVE_8B_LAR_FINAL_SUMMARY.md`: authoritative method and result summary.
- `guard_training/objective_8b_lar_combination_ablation/run_all.py`: C1-C4 runner.
- `guard_training/objective_8b_lar_combination_ablation/README.md`: experiment matrix.

## Integration warning

`unified_v9modify_calibration.py` still reads `od_v3_oof_scores.npz`.  Therefore:

- `od_detector.py`, `od_detector_v2.py`, `od_detector_v3.py` are
  **LEGACY-INTEGRATED**;
- their output must not be described as the current C2 method;
- C2 needs an explicit exported score artifact and integration patch before a
  four-method unified rerun.

The code and summary are present in this copy, but the original offline feature
store/checkpoints may remain outside this directory.
