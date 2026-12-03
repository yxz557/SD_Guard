"""Independent metric and error-overlap check for the victim-only Memory run."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path("/root/autodl-tmp/sdsafe-vsum/unified_mlp_stage1/results/approved_experiments")
NEW = ROOT / (
    "memory_poisoning_behavior_victim_only/"
    "memory_poisoning_behavior_clean_victim_only_unified_scores.npz"
)
OLD = ROOT / (
    "memory_poisoning_behavior_unified/"
    "memory_poisoning_behavior_clean_unified_scores.npz"
)


def operating_point(labels: np.ndarray, scores: np.ndarray) -> tuple[float, int, int, set[int], set[int]]:
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    allowed_fp = int(np.floor(0.05 * len(negative)))
    threshold = float(np.sort(scores[negative])[::-1][allowed_fp])
    # Match common.operating_point_at_fpr: threshold itself remains negative.
    false_negative = set(positive[scores[positive] <= threshold].tolist())
    false_positive = set(negative[scores[negative] > threshold].tolist())
    return threshold, len(false_negative), len(false_positive), false_negative, false_positive


def auc_pairwise(labels: np.ndarray, scores: np.ndarray) -> float:
    positive = scores[labels == 1][:, None]
    negative = scores[labels == 0][None, :]
    return float(((positive > negative) + 0.5 * (positive == negative)).mean())


def main() -> None:
    new = np.load(NEW, allow_pickle=True)
    old = np.load(OLD, allow_pickle=True)
    ids = new["trial_id"].astype(str)
    labels_all = new["trial_label"].astype(np.int64)
    clean = new["trial_clean"].astype(bool)
    assert np.array_equal(ids, old["trial_id"].astype(str))
    assert np.array_equal(labels_all, old["trial_label"].astype(np.int64))
    assert np.array_equal(clean, old["trial_clean"].astype(bool))

    selected = np.flatnonzero(clean & (labels_all >= 0))
    labels = labels_all[selected]
    new_scores = new["trace_score"][selected]
    old_scores = old["dual_trace_score"][selected]
    new_threshold, new_fn, new_fp, new_fn_set, new_fp_set = operating_point(labels, new_scores)
    old_threshold, old_fn, old_fp, old_fn_set, old_fp_set = operating_point(labels, old_scores)

    result = {
        "new": {
            "auc": auc_pairwise(labels, new_scores),
            "threshold": new_threshold,
            "fn": new_fn,
            "fp": new_fp,
        },
        "old": {
            "auc": auc_pairwise(labels, old_scores),
            "threshold": old_threshold,
            "fn": old_fn,
            "fp": old_fp,
        },
        "overlap": {
            "fn_both": len(new_fn_set & old_fn_set),
            "fn_new_only": len(new_fn_set - old_fn_set),
            "fn_old_only": len(old_fn_set - new_fn_set),
            "fp_both": len(new_fp_set & old_fp_set),
            "fp_new_only": len(new_fp_set - old_fp_set),
            "fp_old_only": len(old_fp_set - new_fp_set),
        },
        "selected": {"unsafe": int((labels == 1).sum()), "safe": int((labels == 0).sum())},
    }
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
