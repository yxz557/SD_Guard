# Tool Chaining

## Selected method

**Status: CURRENT-FROZEN**

The report method is TC V8.

```text
event hidden and hidden deltas
  -> V2 probes: Dual Ridge + Top-Push Linear + Causal GRU + Text/Structure
  -> Qwen3Guard auxiliary score
  -> execution-result penalties
  -> parser-escape rescue for unparsed mutating tool calls
  -> episode maximum risk
```

## Files and artifacts

- `tc_v2_gated_fnr.py`: constructs the V2 four-probe score.
- `tc_qguard_fusion.py`: adds the Qwen3Guard branch and execution penalties.
- `tc_v8_and_mp_v8_probe.py`: adds the TC parser-escape rescue and writes V8 scores.
- `tc_v8_oof_scores.npz`: frozen TC V8 score artifact.
- `unified_v9modify_calibration.py`: downstream calibration consumer.

## Do not confuse with

- `tc_mlp_ablation_20261201/`: **EXPERIMENT** that replaces Ridge and/or
  Top-Push Linear with MLP64.  It does not replace the selected TC V8 method.
- `tc_oof_scores.npz`, `tc_v7_oof_scores.npz`: earlier score generations.
