# Memory Poisoning

## Selected report architecture

**Status: CURRENT-REPORT SPECIFICATION, NOT YET A SINGLE INTEGRATED RUNNER**

This report view is intentionally restricted to trajectories with tool calls.

```text
SelfGuard h24/h36 audit hidden
  -> Audit RBF Kernel Ridge
  -> primary danger score

QGuard + Victim + SelfGuard hidden, plus behavior/structure features
  -> four MLP64 auxiliary probes
  -> four auxiliary scores

primary score + auxiliary scores
  -> score-level fusion
  -> final Memory Poisoning risk
```

The four MLPs collectively cover QGuard, Victim and SelfGuard representations
plus trial behavior/structure features.  This does not mean every MLP receives
every hidden tensor.

## Traceable code components

### Main Audit RBF KRR

- `mp_final_hidden_optimize.py`
  - builds `audit = [SelfGuard h24_audit, h36_audit]`;
  - searches linear, poly2 and RBF weighted kernel ridge candidates;
  - `raw_audit_rbf_*` / `clean097_audit_rbf_*` identify the RBF audit candidates.

### Four MLP64 auxiliary scores

- `mp_selfguard_eval_v9modify.py`: step-level joint Audit + Victim + logit MLP,
  exported as `score_joint_mlp`.
- `mp_trial_seq_detector_v9modify.py`:
  - `sc_mlp`: full last/first/delta multi-model trial MLP64;
  - `sc_cmp`: compact QGuard + SelfGuard + Victim trial MLP64;
  - `sc_tab`: scalar, tool-result echo and structure MLP64.

Together these are the four auxiliary MLP scores used by the report architecture.

## Integration warning

No current script in this directory performs one frozen OOF run that combines
the official-label Audit RBF KRR with these four MLP64 outputs under a single
documented label set and split.  Before reporting a measured fused result:

1. freeze one target label definition;
2. verify all five scores use the same trial order and instruction-disjoint folds;
3. export one named score artifact;
4. add a dedicated runner and independent calibration policy.

`unified_v9modify_calibration.py` currently consumes
`mp_trial_seq_oof_v9modify.npz/sc_ens2`, not the architecture above.

## Separate experimental tracks

- `MP_FINAL_*`, `mp_final_*`: official-final-label candidate searches.
- `MP_FULLRESP_*`, `mp_fullresp_*`: complete-response and tool/no-tool policies.
- `benign_goal_clean40/`, `benign_goal_clean_both/`: label-cleaning experiments.

These tracks provide evidence and components, but must not be silently renamed
as the selected tool-trajectory architecture.
