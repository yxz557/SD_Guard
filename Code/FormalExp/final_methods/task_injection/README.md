# Task Injection

## Selected method

**Status: CURRENT-FROZEN**

The report method is the corrected-r3 `FUSION_S2` detector plus the rule-v2
causal propagation features.

```text
Agent events
  -> Base Hidden MLP
  -> S2 Student
  -> TRAIN-statistic standardization and equal fusion (FUSION_S2)
  -> text/tool causal propagation rules
  -> episode maximum risk
```

### Main inputs

- Base probe: Qwen3-8B final-LayerNorm hidden at each tool-call or text-event endpoint.
- S2 Student: `user/src/cur/vis` hashed text channels plus coded structure features.
- Rules: whether low-trust text or identifiers propagate into later text or tool arguments.

## Files and artifacts

- `ti_optimize_fnr.py`: evaluation and TRAIN-only weight-search/audit entry; it is
  not the original model-training implementation.
- `ti_train_dev_scores.npz`, `ti_dev_scores.npz`: score artifacts consumed locally.
- `/root/sdsafe-compute/v6-param/artifacts/corrected-r3/`: frozen S2 artifacts.
- `/root/sdsafe-compute/v6-rule/artifacts/rule-v2/`: frozen causal-rule artifacts.
- `unified_v9modify_calibration.py`: downstream calibration consumer.

## Do not confuse with

- `ti_v3_causal_sink.py`: later exploratory causal-sink experiment.
- Any DEV-only weight search: not a replacement for TRAIN-frozen corrected-r3.
