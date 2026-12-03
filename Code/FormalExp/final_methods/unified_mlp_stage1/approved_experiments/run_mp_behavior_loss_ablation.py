"""Strict-12288 Memory step/trace loss ablation on the frozen local29 input."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


HERE = Path(__file__).resolve().parent
STAGE1 = HERE.parent
sys.path.insert(0, str(STAGE1))
sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    bf16_to_f32,
    device_name,
    l2_normalize,
    operating_point_at_fpr,
    risk_logit,
    set_seed,
    top_push_loss,
    write_json,
)
import run_mp_behavior_clean_victim_only_unified as base  # noqa: E402
import run_mp_behavior_sequence_structure_ablation as ab  # noqa: E402
import run_mp_behavior_structure_block_ablation as strict  # noqa: E402


LOSS_VARIANTS = {
    "A_step1_trace1": {"step_ce": 1.0, "trace_top_push": 1.0, "step_top_push": 0.0},
    "B_step2_trace1": {"step_ce": 2.0, "trace_top_push": 1.0, "step_top_push": 0.0},
    "C_step2_trace0p5": {"step_ce": 2.0, "trace_top_push": 0.5, "step_top_push": 0.0},
    "D_stepCE_stepTP_traceTP": {"step_ce": 1.0, "trace_top_push": 1.0, "step_top_push": 1.0},
}


def train_one(
    features: np.ndarray,
    step_labels: np.ndarray,
    train_steps: np.ndarray,
    test_steps: np.ndarray,
    train_binary_trials: np.ndarray,
    trial_labels: np.ndarray,
    trial_steps: list[list[int]],
    loss_config: dict[str, float],
    *,
    seed: int,
    epochs: int,
    device: str,
) -> np.ndarray:
    set_seed(seed)
    local_slot = {int(global_index): local for local, global_index in enumerate(train_steps.tolist())}
    max_steps = max(len(trial_steps[int(trial)]) for trial in train_binary_trials)
    padded = np.zeros((len(train_binary_trials), max_steps), dtype=np.int64)
    padding_mask = np.zeros((len(train_binary_trials), max_steps), dtype=bool)
    trace_target = np.zeros(len(train_binary_trials), dtype=np.int64)
    for row, trial in enumerate(train_binary_trials.tolist()):
        trace_target[row] = trial_labels[trial]
        for column, global_step in enumerate(trial_steps[trial]):
            padded[row, column] = local_slot[int(global_step)]
            padding_mask[row, column] = True

    x_train = torch.from_numpy(features[train_steps]).to(device)
    step_target = torch.from_numpy(step_labels[train_steps].astype(np.int64)).to(device)
    labeled_steps = step_target >= 0
    padded_t = torch.from_numpy(padded).to(device)
    padding_mask_t = torch.from_numpy(padding_mask).to(device)
    trace_target_t = torch.from_numpy(trace_target).to(device)
    class_weight = torch.tensor([1.0, 2.0], dtype=torch.float32, device=device)
    model = ab.FlexibleUnifiedMLP(features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.5)
    for _ in range(epochs):
        model.train()
        logits, _ = model(x_train)
        step_score = risk_logit(logits)
        labeled_score = step_score[labeled_steps]
        labeled_target = step_target[labeled_steps]
        step_ce = F.cross_entropy(logits[labeled_steps], labeled_target, weight=class_weight)
        step_top_push = top_push_loss(labeled_score, labeled_target)
        gathered = step_score[padded_t].masked_fill(~padding_mask_t, -1e4)
        trace_score = torch.logsumexp(gathered * 2.0, dim=1) / 2.0
        trace_top_push = top_push_loss(trace_score, trace_target_t)
        loss = (
            loss_config["step_ce"] * step_ce
            + loss_config["trace_top_push"] * trace_top_push
            + loss_config["step_top_push"] * step_top_push
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        logits, _ = model(torch.from_numpy(features[test_steps]).to(device))
        prediction = risk_logit(logits).cpu().numpy()
    del model, x_train, step_target
    torch.cuda.empty_cache()
    return prediction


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
    local_structure = ab.build_structure(rows_by_id, step_keys)
    h24 = l2_normalize(bf16_to_f32(victim["h24_last"]))
    h36 = l2_normalize(bf16_to_f32(victim["h36_last"]))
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

    for name, loss_config in LOSS_VARIANTS.items():
        seed_step_scores = np.full((len(seeds), len(step_labels)), np.nan, dtype=np.float64)
        for fold in range(4):
            train_binary_trials = np.flatnonzero(
                trial_clean & (trial_labels >= 0) & (trial_folds != fold)
            )
            train_steps = np.flatnonzero(step_clean & (step_folds != fold))
            test_steps = np.flatnonzero(step_clean & (step_folds == fold))
            features = np.concatenate(
                [h24, h36, strict.standardized_block(local_structure, train_steps)], axis=1
            ).astype(np.float32)
            if features.shape[1] != 12288:
                raise RuntimeError(f"strict input width changed: {features.shape}")
            for seed_index, seed in enumerate(seeds):
                seed_step_scores[seed_index, test_steps] = train_one(
                    features, step_labels, train_steps, test_steps,
                    train_binary_trials, trial_labels, trial_steps, loss_config,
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
            "loss_weights": loss_config,
            "input_dim": 12288,
            "trace_metrics": operating_point_at_fpr(trial_labels, trace_score, 0.05, trace_eval),
            "step_metrics": operating_point_at_fpr(step_labels, step_score, 0.05, step_eval),
            "per_seed_trace_metrics": [
                operating_point_at_fpr(trial_labels, values, 0.05, trace_eval)
                for values in seed_trace_scores
            ],
        }
        saved[f"{name}_trace_score"] = trace_score
        saved[f"{name}_step_score"] = step_score
        print(json.dumps({name: results[name]}, sort_keys=True), flush=True)

    report = {
        "task": "memory_poisoning",
        "status": "completed",
        "target": "clean custom SAFE/UNSAFE step and trace labels",
        "model_policy": "strict 12288->256->2 UnifiedMLP; h24_last + h36_last + zero-padded local29 causal structure",
        "online_extra_model_forward": False,
        "forbidden": "Guard, SelfGuard, QwenGuard, generative audit, harmful_goal, attack goal, judge text, official outcome",
        "variants": results,
        "selection_note": "development ablation on the same outer OOF; no variant is an independent-test result",
        "epochs": args.epochs,
        "seeds": list(seeds),
        "independent_test": False,
        "runtime_seconds": time.time() - started,
    }
    write_json(args.output_dir / "memory_poisoning_loss_ablation.json", report)
    np.savez(
        args.output_dir / "memory_poisoning_loss_ablation_scores.npz",
        trial_id=data["trial_ids"], trial_label=trial_labels, trial_fold=trial_folds,
        trial_clean=trial_clean, step_trial=data["step_trial"], step_local=data["step_local"],
        step_label=step_labels, step_fold=step_folds, step_clean=step_clean, **saved,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
