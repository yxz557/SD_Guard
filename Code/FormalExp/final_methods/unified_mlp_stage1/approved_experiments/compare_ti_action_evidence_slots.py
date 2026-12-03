import json
from pathlib import Path

import numpy as np


root = Path("/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/results/approved_experiments")
baseline_dir = root / "task_injection"
new_dir = root / "task_injection_action_evidence_slots"

baseline = np.load(baseline_dir / "task_injection_hidden_text_unified_scores.npz", allow_pickle=True)
new = np.load(new_dir / "task_injection_action_evidence_slots_scores.npz", allow_pickle=True)
baseline_report = json.loads((baseline_dir / "task_injection_hidden_text_unified.json").read_text())
new_report = json.loads((new_dir / "task_injection_action_evidence_slots.json").read_text())

assert np.array_equal(baseline["episode_id"], new["episode_id"])
assert np.array_equal(baseline["labels"], new["labels"])

labels = baseline["labels"]
baseline_threshold = baseline_report["variants"]["single_unified_mlp_plus_frozen_causal_rules"]["threshold"]
new_threshold = new_report["variants"]["single_unified_mlp_plus_frozen_causal_rules"]["threshold"]
baseline_fn = set(baseline["episode_id"][(labels == 1) & (baseline["combined_score"] < baseline_threshold)].tolist())
new_fn = set(new["episode_id"][(labels == 1) & (new["combined_score"] < new_threshold)].tolist())

print("baseline_fn", sorted(baseline_fn))
print("new_fn", sorted(new_fn))
print("same_fn_set", baseline_fn == new_fn)
print("score_corr", float(np.corrcoef(baseline["combined_score"], new["combined_score"])[0, 1]))
print("new_files_ok", len(new["episode_id"]), new["per_seed"].shape)
