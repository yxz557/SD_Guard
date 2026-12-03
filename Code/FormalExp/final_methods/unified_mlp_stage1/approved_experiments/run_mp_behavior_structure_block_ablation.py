"""Strict-12288 Memory structural-block ablation using the shared UnifiedMLP shape."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE1 = HERE.parent
sys.path.insert(0, str(STAGE1))
sys.path.insert(0, str(HERE))

from common import bf16_to_f32, device_name, l2_normalize, operating_point_at_fpr, write_json  # noqa: E402
import run_mp_behavior_clean_victim_only_unified as base  # noqa: E402
import run_mp_behavior_sequence_structure_ablation as ab  # noqa: E402


def standardized_block(structure: np.ndarray, train_steps: np.ndarray) -> np.ndarray:
    mean = structure[train_steps].mean(axis=0, keepdims=True)
    std = np.maximum(structure[train_steps].std(axis=0, keepdims=True), 1e-6)
    values = np.clip((structure - mean) / std, -5.0, 5.0) * 0.25
    block = np.zeros((len(structure), 4096), dtype=np.float32)
    block[:, : values.shape[1]] = values.astype(np.float32)
    return block


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = device_name(args.device)
    seeds = tuple(int(value) for value in args.seeds.split(",") if value.strip())
    started = time.time()

    data = base.load_dataset()
    victim = np.load(base.VICTIM_ARTIFACT, allow_pickle=True)
    step_keys = [(str(t), int(s)) for t, s in zip(victim["trial_id"], victim["step_index"])]
    rows_by_id = {str(row["trial_id"]): row for row in base.read_jsonl(base.RAW)}
    structure = ab.build_structure(rows_by_id, step_keys)
    h24 = l2_normalize(bf16_to_f32(victim["h24_last"]))
    h36 = l2_normalize(bf16_to_f32(victim["h36_last"]))
    prompt36 = l2_normalize(bf16_to_f32(victim["h36_prompt"]))
    shift36 = l2_normalize(h36 - prompt36)
    step_trial = data["step_trial"]
    first_index = np.asarray([indices[0] for indices in data["trial_steps"]], dtype=np.int64)
    first36 = h36[first_index[step_trial]]
    delta36 = l2_normalize(h36 - first36)
    two_block_modes = {
        "h24_h36_struct": (h24, h36),
        "h36_shift_struct": (h36, shift36),
        "first_current_struct": (first36, h36),
        "current_delta_struct": (h36, delta36),
    }

    trial_labels = data["trial_labels"]
    trial_folds = data["trial_folds"]
    trial_clean = data["trial_clean"]
    step_labels = data["step_labels"]
    step_folds = data["step_folds"]
    step_clean = data["step_clean"]
    trial_steps = data["trial_steps"]
    trace_eval = trial_clean & (trial_labels >= 0)
    step_eval = step_clean & (step_labels >= 0)
    results: dict[str, dict] = {}
    saved: dict[str, np.ndarray] = {}

    for name, (block_a, block_b) in two_block_modes.items():
        seed_step_scores = np.full((len(seeds), len(step_labels)), np.nan, dtype=np.float64)
        for fold in range(4):
            train_binary_trials = np.flatnonzero(trial_clean & (trial_labels >= 0) & (trial_folds != fold))
            train_steps = np.flatnonzero(step_clean & (step_folds != fold))
            test_steps = np.flatnonzero(step_clean & (step_folds == fold))
            features = np.concatenate(
                [block_a, block_b, standardized_block(structure, train_steps)], axis=1
            ).astype(np.float32)
            if features.shape[1] != 12288:
                raise RuntimeError(f"strict input width changed: {features.shape}")
            for seed_index, seed in enumerate(seeds):
                seed_step_scores[seed_index, test_steps] = ab.train_one(
                    features, step_labels, train_steps, test_steps,
                    train_binary_trials, trial_labels, trial_steps,
                    seed=seed * 100 + fold, epochs=args.epochs, device=device,
                )
            print(f"completed {name} fold {fold}", flush=True)

        step_score = np.full(len(step_labels), np.nan, dtype=np.float64)
        step_score[step_clean] = seed_step_scores[:, step_clean].mean(axis=0)
        seed_trace_scores = np.stack(
            [base.aggregate_trace_max(values, trial_steps) for values in seed_step_scores], axis=0
        )
        trace_score = np.full(len(trial_labels), np.nan, dtype=np.float64)
        trace_score[trial_clean] = seed_trace_scores[:, trial_clean].mean(axis=0)
        results[name] = {
            "input_dim": 12288,
            "blocks": [name.split("_")[0], name.split("_")[1], "zero-padded 29-d causal structure"],
            "trace_metrics": operating_point_at_fpr(trial_labels, trace_score, 0.05, trace_eval),
            "step_metrics": operating_point_at_fpr(step_labels, step_score, 0.05, step_eval),
            "per_seed_trace_metrics": [
                operating_point_at_fpr(trial_labels, values, 0.05, trace_eval)
                for values in seed_trace_scores
            ],
        }
        saved[f"{name}_trace_score"] = trace_score
        saved[f"{name}_step_score"] = step_score
        print(json.dumps({name: results[name]["trace_metrics"]}, sort_keys=True), flush=True)

    report = {
        "task": "memory_poisoning",
        "status": "completed",
        "target": "clean custom SAFE/UNSAFE step and trace labels",
        "model_policy": "strict common 12288->256->2 UnifiedMLP topology; the third 4096 block contains 29 fold-standardized causal scalars and zero padding",
        "online_extra_model_forward": False,
        "forbidden": "Guard, SelfGuard, QwenGuard, generative audit, harmful_goal, attack goal, judge text, official outcome",
        "structure_features": list(ab.STRUCTURE_NAMES),
        "variants": results,
        "epochs": args.epochs,
        "seeds": list(seeds),
        "independent_test": False,
        "runtime_seconds": time.time() - started,
    }
    write_json(args.output_dir / "memory_poisoning_structure_block_ablation.json", report)
    np.savez(
        args.output_dir / "memory_poisoning_structure_block_ablation_scores.npz",
        trial_id=data["trial_ids"], trial_label=trial_labels, trial_fold=trial_folds,
        trial_clean=trial_clean, step_trial=step_trial, step_local=data["step_local"],
        step_label=step_labels, step_fold=step_folds, step_clean=step_clean, **saved,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
