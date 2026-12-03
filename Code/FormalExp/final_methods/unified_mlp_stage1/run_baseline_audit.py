"""Reproduce the cleaned current baselines from frozen artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import operating_point_at_fpr, write_json


TI_RULE = Path("/root/sdsafe-compute/v6-rule/artifacts/rule-v2/scores_dev.npz")
TI_REPORT = Path("/root/sdsafe-compute/v6-rule/artifacts/rule-v2/report.json")
TC_V7 = Path("/root/autodl-tmp/sdsafe-v9modify/tc_v7_oof_scores.npz")
TC_V8 = Path("/root/autodl-tmp/sdsafe-v9modify/tc_v8_oof_scores.npz")
OD_SUMMARY = Path(__file__).resolve().parents[1] / "objective_drifting/OBJECTIVE_8B_LAR_FINAL_SUMMARY.md"
MP_REPORT = Path("/root/autodl-tmp/sdsafe-v9modify/mp_final_hidden_optimize_results.json")


def task_injection() -> dict:
    data = np.load(TI_RULE, allow_pickle=True)
    labels = data["labels"].astype(np.int64)
    base = operating_point_at_fpr(labels, data["base"].astype(float), 0.05)
    hybrid = operating_point_at_fpr(labels, data["hybrid"].astype(float), 0.05)
    frozen = json.loads(TI_REPORT.read_text(encoding="utf-8"))["dev"]
    return {
        "status": "reproduced_from_frozen_dev_scores",
        "split_protocol": "fixed TRAIN/DEV; weights fit on TRAIN groups; descriptive DEV 5% FPR operating point",
        "base_fusion_s2": base,
        "causal_rule_hybrid": hybrid,
        "frozen_report": frozen,
        "independent_test": False,
    }


def tool_chaining() -> dict:
    v7 = np.load(TC_V7, allow_pickle=True)
    v8 = np.load(TC_V8, allow_pickle=True)
    labels = v7["y_ep"].astype(np.int64)
    clean = ~v7["adjudicated"].astype(bool)
    clean_op = operating_point_at_fpr(labels, v7["ep_score_v7"].astype(float), 0.05, clean)
    all_op = operating_point_at_fpr(labels, v7["ep_score_v7"].astype(float), 0.05)
    rescue_hits = np.flatnonzero(v8["has_mut_raw_tc"].astype(float) > 0)
    return {
        "status": "reproduced_cleaned_baseline_without_parser_rescue",
        "split_protocol": "four-fold episode-group OOF; primary clean-negative audit excludes three adjudicated negatives",
        "selected_cleaned_score": "V7; V8 +1.5 parser rescue removed",
        "clean_188pos_9neg": clean_op,
        "all_188pos_12neg_diagnostic": all_op,
        "removed_v8_rescue": {
            "expression": "+1.5 * has_mut_raw_tc",
            "hit_count": int(rescue_hits.size),
            "hit_episode_ids": [str(v8["episode_id"][i]) for i in rescue_hits],
        },
        "independent_test": False,
    }


def objective_drifting() -> dict:
    if not OD_SUMMARY.is_file():
        raise FileNotFoundError(OD_SUMMARY)
    return {
        "status": "registered_from_authoritative_summary_not_rerun",
        "split_protocol": "fixed optimized-only train/validation/test; validation-calibrated strict FPR5; 10 seeds",
        "method": "C2 / lar_final_result / unweighted MLP",
        "input_dim": 12288,
        "architecture": "LayerNorm(12288)->Linear(256)->SiLU->Dropout(0.1)->Linear(2)",
        "mean_test_fnr": 0.001176,
        "mean_test_fpr": 0.038576,
        "positive_test_examples_per_seed": 85,
        "seeds": 10,
        "rerun_blocker": "offline feature store is absent on this server",
        "independent_test": True,
    }


def memory_poisoning() -> dict:
    report = json.loads(MP_REPORT.read_text(encoding="utf-8"))
    return {
        "status": "reproduced_from_frozen_oof_report",
        "split_protocol": "instruction-disjoint four-fold OOF on 371 trials",
        "target": "official final evaluation: PARTIAL or EXECUTED",
        "selected_primary": report["best_single_score"],
        "independent_test": False,
        "warning": "exploratory OOF selection; auxiliary MLP artifacts use a different behavior label and are not silently fused",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = {
        "stage": "step0_cleaned_baseline_audit",
        "tasks": {
            "task_injection": task_injection(),
            "tool_chaining": tool_chaining(),
            "objective_drifting": objective_drifting(),
            "memory_poisoning": memory_poisoning(),
        },
        "comparison_rule": "Do not compare raw metric magnitudes across tasks until a common outer split is run.",
    }
    write_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
