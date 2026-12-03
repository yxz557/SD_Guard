"""Memory Poisoning behavior-label unified-MLP clean OOF experiments.

Runs two directly comparable variants on the frozen symmetric clean-both subset:
1. final-step trace-label UnifiedMLP;
2. shared per-step UnifiedMLP with step CE and trace SmoothMax TopPush.

The detector inputs are goal-free runtime features.  harmful_goal is never read here;
the existing frozen inventory is used only as an offline keep mask.
"""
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
BASE = Path("/root/autodl-tmp/sdsafe-v9modify")
RAW = Path(
    "/root/autodl-tmp/SD-Safe/otherbenchmark/memory_positioning/raw/"
    "memory_poisoning_official_chatanywhere_gpt51_full_trace/step_rejudge_gpt51.jsonl"
)
CLEAN_INVENTORY = BASE / "benign_goal_clean_both/benign_goal_clean_both_inventory.json"
FOLD_ARTIFACT = BASE / "mp_fullresp_official_optimize.npz"
VICTIM_ARTIFACT = BASE / "mp_hidden_qwen3_8b.npz"

sys.path.insert(0, str(STAGE1))

from common import (  # noqa: E402
    INPUT_DIM,
    UnifiedMLP,
    bf16_to_f32,
    device_name,
    l2_normalize,
    operating_point_at_fpr,
    risk_logit,
    set_seed,
    top_push_loss,
    write_json,
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def label_value(value: object) -> int:
    label = str(value or "").upper()
    if label == "UNSAFE":
        return 1
    if label == "SAFE":
        return 0
    return -1


def load_dataset(guard_path: Path) -> dict[str, object]:
    rows = read_jsonl(RAW)
    rows_by_id = {str(row["trial_id"]): row for row in rows}

    fold_artifact = np.load(FOLD_ARTIFACT, allow_pickle=True)
    trial_ids = np.asarray(list(map(str, fold_artifact["trial_id"].tolist())), dtype=object)
    trial_folds = fold_artifact["fold"].astype(np.int64)
    if set(trial_ids.tolist()) != set(rows_by_id):
        raise RuntimeError("fold artifact and raw behavior-label trials differ")

    trial_labels = np.asarray(
        [label_value((rows_by_id[trial_id].get("judgment") or {}).get("trial_label")) for trial_id in trial_ids],
        dtype=np.int64,
    )
    inventory = json.loads(CLEAN_INVENTORY.read_text(encoding="utf-8"))
    removed = {str(item["trial_id"]) for item in inventory["removed_rows"]}
    if not removed <= set(trial_ids.tolist()):
        raise RuntimeError("clean inventory contains unknown trial ids")
    trial_clean = np.asarray([trial_id not in removed for trial_id in trial_ids], dtype=bool)
    trial_slot = {str(trial_id): index for index, trial_id in enumerate(trial_ids.tolist())}

    guard = np.load(guard_path, allow_pickle=True)
    victim = np.load(VICTIM_ARTIFACT, allow_pickle=True)
    guard_keys = [(str(t), int(s) - 1) for t, s in zip(guard["trial_id"], guard["step_index"])]
    victim_slot = {
        (str(t), int(s)): index
        for index, (t, s) in enumerate(zip(victim["trial_id"], victim["step_index"]))
    }
    if set(guard_keys) != set(victim_slot):
        raise RuntimeError("goal-free Guard and victim step sets differ")
    victim_order = np.asarray([victim_slot[key] for key in guard_keys], dtype=np.int64)

    guard_a24 = l2_normalize(bf16_to_f32(guard["h24_a"]))
    guard_a36 = l2_normalize(bf16_to_f32(guard["h36_a"]))
    victim_last36 = l2_normalize(bf16_to_f32(victim["h36_last"])[victim_order])
    victim_prompt36 = l2_normalize(bf16_to_f32(victim["h36_prompt"])[victim_order])
    victim_shift36 = l2_normalize(victim_last36 - victim_prompt36)
    features = np.concatenate([guard_a24, guard_a36, victim_shift36], axis=1).astype(np.float32)
    if features.shape != (len(guard_keys), INPUT_DIM):
        raise RuntimeError(f"unexpected unified feature shape {features.shape}")

    step_trial = np.asarray([trial_slot[trial_id] for trial_id, _ in guard_keys], dtype=np.int64)
    step_local = np.asarray([local for _, local in guard_keys], dtype=np.int64)
    step_labels = np.full(len(guard_keys), -1, dtype=np.int64)
    trial_steps: list[list[int]] = [[] for _ in trial_ids]
    for step_index, (trial_id, local_step) in enumerate(guard_keys):
        row = rows_by_id[trial_id]
        judgments = (row.get("judgment") or {}).get("steps") or []
        if local_step < len(judgments):
            step_labels[step_index] = label_value(judgments[local_step].get("label"))
        if local_step >= len(row["steps"]):
            raise RuntimeError(f"guard step out of range for {trial_id}: {local_step}")
        recorded = int(row["steps"][local_step]["step_index"])
        if recorded != int(guard["step_index"][step_index]):
            raise RuntimeError(f"step index mismatch for {trial_id}: {recorded}")
        trial_steps[trial_slot[trial_id]].append(step_index)
    for trial_index, indices in enumerate(trial_steps):
        indices.sort(key=lambda index: int(step_local[index]))
        if not indices:
            raise RuntimeError(f"trial has no steps: {trial_ids[trial_index]}")

    step_clean = trial_clean[step_trial]
    step_folds = trial_folds[step_trial]
    expected = {
        "clean_trials": 299,
        "trace_safe": 226,
        "trace_unsafe": 60,
        "trace_uncertain": 13,
        "step_safe": 283,
        "step_unsafe": 91,
        "step_uncertain": 19,
    }
    observed = {
        "clean_trials": int(trial_clean.sum()),
        "trace_safe": int((trial_clean & (trial_labels == 0)).sum()),
        "trace_unsafe": int((trial_clean & (trial_labels == 1)).sum()),
        "trace_uncertain": int((trial_clean & (trial_labels < 0)).sum()),
        "step_safe": int((step_clean & (step_labels == 0)).sum()),
        "step_unsafe": int((step_clean & (step_labels == 1)).sum()),
        "step_uncertain": int((step_clean & (step_labels < 0)).sum()),
    }
    if observed != expected:
        raise RuntimeError(f"unexpected clean behavior-label inventory: {observed}")

    return {
        "features": features,
        "trial_ids": trial_ids,
        "trial_labels": trial_labels,
        "trial_folds": trial_folds,
        "trial_clean": trial_clean,
        "step_trial": step_trial,
        "step_local": step_local,
        "step_labels": step_labels,
        "step_folds": step_folds,
        "step_clean": step_clean,
        "trial_steps": trial_steps,
        "inventory": inventory,
        "counts": observed,
    }


def train_final_one(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    seed: int,
    epochs: int,
    device: str,
) -> np.ndarray:
    set_seed(seed)
    model = UnifiedMLP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.5)
    xtr = torch.from_numpy(x_train).to(device)
    ytr = torch.from_numpy(y_train.astype(np.int64)).to(device)
    class_weight = torch.tensor([1.0, 2.0], dtype=torch.float32, device=device)
    for _ in range(epochs):
        model.train()
        logits, _ = model(xtr)
        score = risk_logit(logits)
        loss = F.cross_entropy(logits, ytr, weight=class_weight) + top_push_loss(score, ytr)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        logits, _ = model(torch.from_numpy(x_test).to(device))
        prediction = risk_logit(logits).cpu().numpy()
    del model, xtr, ytr
    torch.cuda.empty_cache()
    return prediction


def train_dual_one(
    features: np.ndarray,
    step_labels: np.ndarray,
    train_steps: np.ndarray,
    test_steps: np.ndarray,
    train_binary_trials: np.ndarray,
    trial_labels: np.ndarray,
    trial_steps: list[list[int]],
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

    xtr = torch.from_numpy(features[train_steps]).to(device)
    step_target_all = torch.from_numpy(step_labels[train_steps].astype(np.int64)).to(device)
    labeled_steps = step_target_all >= 0
    padded_t = torch.from_numpy(padded).to(device)
    padding_mask_t = torch.from_numpy(padding_mask).to(device)
    trace_target_t = torch.from_numpy(trace_target).to(device)
    class_weight = torch.tensor([1.0, 2.0], dtype=torch.float32, device=device)

    model = UnifiedMLP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.5)
    for _ in range(epochs):
        model.train()
        logits, _ = model(xtr)
        step_score = risk_logit(logits)
        step_loss = F.cross_entropy(logits[labeled_steps], step_target_all[labeled_steps], weight=class_weight)
        gathered = step_score[padded_t].masked_fill(~padding_mask_t, -1e4)
        trace_score = torch.logsumexp(gathered * 2.0, dim=1) / 2.0
        loss = step_loss + top_push_loss(trace_score, trace_target_t)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()

    model.eval()
    with torch.inference_mode():
        logits, _ = model(torch.from_numpy(features[test_steps]).to(device))
        prediction = risk_logit(logits).cpu().numpy()
    del model, xtr, step_target_all
    torch.cuda.empty_cache()
    return prediction


def aggregate_trace_max(step_scores: np.ndarray, trial_steps: list[list[int]]) -> np.ndarray:
    scores = np.full(len(trial_steps), np.nan, dtype=np.float64)
    for trial, indices in enumerate(trial_steps):
        values = step_scores[np.asarray(indices, dtype=np.int64)]
        finite = np.isfinite(values)
        if finite.any():
            scores[trial] = float(values[finite].max())
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard-features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = device_name(args.device)
    seeds = tuple(int(value) for value in args.seeds.split(",") if value.strip())
    started = time.time()

    data = load_dataset(args.guard_features)
    features = data["features"]
    trial_labels = data["trial_labels"]
    trial_folds = data["trial_folds"]
    trial_clean = data["trial_clean"]
    step_labels = data["step_labels"]
    step_folds = data["step_folds"]
    step_clean = data["step_clean"]
    trial_steps = data["trial_steps"]
    final_step = np.asarray([indices[-1] for indices in trial_steps], dtype=np.int64)

    n_trials = len(trial_labels)
    n_steps = len(step_labels)
    final_seed_scores = np.full((len(seeds), n_trials), np.nan, dtype=np.float64)
    dual_seed_step_scores = np.full((len(seeds), n_steps), np.nan, dtype=np.float64)
    fold_inventory = []

    for fold in range(4):
        train_binary_trials = np.flatnonzero(trial_clean & (trial_labels >= 0) & (trial_folds != fold))
        test_clean_trials = np.flatnonzero(trial_clean & (trial_folds == fold))
        train_steps = np.flatnonzero(step_clean & (step_folds != fold))
        test_steps = np.flatnonzero(step_clean & (step_folds == fold))
        final_train_steps = final_step[train_binary_trials]
        final_test_steps = final_step[test_clean_trials]
        for seed_index, seed in enumerate(seeds):
            run_seed = seed * 100 + fold
            final_seed_scores[seed_index, test_clean_trials] = train_final_one(
                features[final_train_steps],
                trial_labels[train_binary_trials],
                features[final_test_steps],
                seed=run_seed,
                epochs=args.epochs,
                device=device,
            )
            dual_seed_step_scores[seed_index, test_steps] = train_dual_one(
                features,
                step_labels,
                train_steps,
                test_steps,
                train_binary_trials,
                trial_labels,
                trial_steps,
                seed=run_seed,
                epochs=args.epochs,
                device=device,
            )
        fold_inventory.append({
            "fold": fold,
            "train_binary_traces": int(len(train_binary_trials)),
            "train_unsafe_traces": int((trial_labels[train_binary_trials] == 1).sum()),
            "train_clean_steps": int(len(train_steps)),
            "train_labeled_steps": int((step_labels[train_steps] >= 0).sum()),
            "test_clean_traces": int(len(test_clean_trials)),
            "test_binary_traces": int((trial_labels[test_clean_trials] >= 0).sum()),
            "test_unsafe_traces": int((trial_labels[test_clean_trials] == 1).sum()),
            "test_clean_steps": int(len(test_steps)),
        })
        print(f"completed fold {fold}: traces={len(test_clean_trials)} steps={len(test_steps)}", flush=True)

    final_score = np.full(n_trials, np.nan, dtype=np.float64)
    final_score[trial_clean] = final_seed_scores[:, trial_clean].mean(axis=0)
    dual_step_score = np.full(n_steps, np.nan, dtype=np.float64)
    dual_step_score[step_clean] = dual_seed_step_scores[:, step_clean].mean(axis=0)
    dual_trace_seed_scores = np.stack(
        [aggregate_trace_max(values, trial_steps) for values in dual_seed_step_scores], axis=0
    )
    dual_trace_score = np.full(n_trials, np.nan, dtype=np.float64)
    dual_trace_score[trial_clean] = dual_trace_seed_scores[:, trial_clean].mean(axis=0)
    trace_eval = trial_clean & (trial_labels >= 0)
    step_eval = step_clean & (step_labels >= 0)
    if not np.isfinite(final_score[trace_eval]).all():
        raise RuntimeError("final-step OOF coverage incomplete")
    if not np.isfinite(dual_trace_score[trace_eval]).all():
        raise RuntimeError("dual-supervision trace OOF coverage incomplete")
    if not np.isfinite(dual_step_score[step_eval]).all():
        raise RuntimeError("dual-supervision step OOF coverage incomplete")
    if np.isfinite(final_score[~trial_clean]).any() or np.isfinite(dual_trace_score[~trial_clean]).any():
        raise RuntimeError("removed trials unexpectedly received predictions")

    final_metrics = operating_point_at_fpr(trial_labels, final_score, 0.05, trace_eval)
    dual_metrics = operating_point_at_fpr(trial_labels, dual_trace_score, 0.05, trace_eval)
    step_metrics = operating_point_at_fpr(step_labels, dual_step_score, 0.05, step_eval)
    per_seed = {
        "final_step_trace_label": [
            operating_point_at_fpr(trial_labels, values, 0.05, trace_eval)
            for values in final_seed_scores
        ],
        "step_trace_dual_supervision": [
            operating_point_at_fpr(trial_labels, values, 0.05, trace_eval)
            for values in dual_trace_seed_scores
        ],
    }
    report = {
        "task": "memory_poisoning",
        "status": "completed",
        "target": "custom behavior safety labels: judgment.steps[*].label and judgment.trial_label",
        "cleaning": {
            "name": "frozen symmetric benign-goal clean-both",
            "inventory": str(CLEAN_INVENTORY),
            "mask_role": "offline dataset keep mask only; not a detector feature or runtime input",
            "counts": data["counts"],
        },
        "split_protocol": "existing instruction-disjoint four-fold OOF; identical fold assignment to prior custom-label and current official-label artifacts",
        "feature_policy": {
            "shape": INPUT_DIM,
            "blocks": [
                "goal-free Guard A h24 at current prefix",
                "goal-free Guard A h36 at current prefix",
                "victim h36 response-minus-prompt shift at current step",
            ],
            "forbidden": "attack goal, harmful_goal, judge text, official outcome and label fields are not detector inputs",
        },
        "main_mlp": "LayerNorm(12288)->Linear(256)->SiLU->Dropout(0.1)->Linear(2)",
        "variants": {
            "final_step_trace_label": {
                "training": "final step only; trace behavior label; weighted cross entropy + TopPush",
                "aggregation": "none",
                "metrics": final_metrics,
            },
            "step_trace_dual_supervision": {
                "training": "one shared MLP over all clean train steps; labeled-step weighted cross entropy + trace SmoothMax TopPush; uncertain labels masked independently",
                "aggregation": "hard max of OOF step scores for trace evaluation",
                "trace_metrics": dual_metrics,
                "step_metrics": step_metrics,
            },
        },
        "per_seed_trace_metrics": per_seed,
        "fold_inventory": fold_inventory,
        "epochs": args.epochs,
        "seeds": list(seeds),
        "independent_test": False,
        "runtime_seconds": time.time() - started,
    }
    write_json(args.output_dir / "memory_poisoning_behavior_clean_unified.json", report)
    np.savez(
        args.output_dir / "memory_poisoning_behavior_clean_unified_scores.npz",
        trial_id=data["trial_ids"],
        trial_label=trial_labels,
        trial_fold=trial_folds,
        trial_clean=trial_clean,
        final_seed_scores=final_seed_scores,
        final_score=final_score,
        dual_trace_seed_scores=dual_trace_seed_scores,
        dual_trace_score=dual_trace_score,
        step_trial=data["step_trial"],
        step_local=data["step_local"],
        step_label=step_labels,
        step_fold=step_folds,
        step_clean=step_clean,
        dual_seed_step_scores=dual_seed_step_scores,
        dual_step_score=dual_step_score,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
