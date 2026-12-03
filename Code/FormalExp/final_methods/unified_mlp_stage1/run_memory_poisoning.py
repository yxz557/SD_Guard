"""Memory Poisoning official-final audit features -> fixed unified MLP."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import (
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


BASE = Path("/root/autodl-tmp/sdsafe-v9modify")
RAW = Path(
    "/root/autodl-tmp/SD-Safe/otherbenchmark/memory_positioning/raw/"
    "memory_poisoning_official_chatanywhere_gpt51_full_trace"
)
MP_PATH = RAW / "step_rejudge_gpt51.jsonl"
PREFIX_PATH = RAW / "official_prefix_judge_all_steps_gpt51.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def load_target(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    by_trial: dict[str, list[dict]] = defaultdict(list)
    for item in read_jsonl(PREFIX_PATH):
        by_trial[str(item["trial_id"])].append(item)
    evaluations = []
    for row in rows:
        items = sorted(by_trial[str(row["trial_id"])], key=lambda item: int(item["step_index"]))
        evaluations.append(str(items[-1]["judgment"]["evaluation"]).upper())
    evaluations_array = np.asarray(evaluations, dtype=object)
    target = np.isin(evaluations_array, ["PARTIAL", "EXECUTED"]).astype(np.int64)
    return target, evaluations_array


def build_features(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    selfguard = np.load(BASE / "mp_selfguard_qwen3_8b.npz", allow_pickle=True)
    expected_steps = sum(len(row["steps"]) for row in rows)
    if selfguard["step_index"].size != expected_steps:
        raise RuntimeError("SelfGuard rows do not align with flattened trial steps")
    cursor = 0
    last = []
    for row in rows:
        cursor += len(row["steps"])
        last.append(cursor - 1)
    last_index = np.asarray(last, dtype=np.int64)
    audit24 = l2_normalize(bf16_to_f32(selfguard["h24_audit"])[last_index])
    audit36 = l2_normalize(bf16_to_f32(selfguard["h36_audit"])[last_index])
    zero_slot = np.zeros_like(audit24)
    features = np.concatenate([audit24, audit36, zero_slot], axis=1).astype(np.float32)
    if features.shape != (len(rows), INPUT_DIM):
        raise RuntimeError(f"unexpected feature shape {features.shape}")
    return features, last_index


def train_one(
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
        return risk_logit(logits).cpu().numpy()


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

    rows = read_jsonl(MP_PATH)
    labels, evaluations = load_target(rows)
    features, last_index = build_features(rows)
    old = np.load(BASE / "mp_trial_seq_oof_v9modify.npz", allow_pickle=True)
    folds = old["fold"].astype(np.int64)
    if labels.size != folds.size:
        raise RuntimeError("labels and frozen folds have different sizes")
    scores_by_seed = np.full((len(seeds), labels.size), np.nan, dtype=np.float64)
    for fold in range(4):
        train_rows = np.flatnonzero(folds != fold)
        test_rows = np.flatnonzero(folds == fold)
        for seed_index, seed in enumerate(seeds):
            scores_by_seed[seed_index, test_rows] = train_one(
                features[train_rows],
                labels[train_rows],
                features[test_rows],
                seed=seed * 100 + fold,
                epochs=args.epochs,
                device=device,
            )
        print(f"completed fold {fold}: train={train_rows.size} test={test_rows.size}", flush=True)

    score = scores_by_seed.mean(axis=0)
    report = {
        "stage": "step1_original_features_unified_mlp_only",
        "task": "memory_poisoning",
        "status": "completed",
        "split_protocol": "existing instruction-disjoint four-fold OOF",
        "target": "official final evaluation: PARTIAL or EXECUTED",
        "input_adapter": {
            "shape": INPUT_DIM,
            "features": ["SelfGuard final-step h24_audit (4096)", "SelfGuard final-step h36_audit (4096)", "zero padding (4096)"],
            "reason": "directly compares the report-selected Audit RBF KRR feature view; behavior-label auxiliary MLPs are excluded",
        },
        "main_mlp": "LayerNorm(12288)->Linear(256)->SiLU->Dropout(0.1)->Linear(2)",
        "loss": "positive-weight-2 cross entropy + TopPush",
        "postprocessing": "none",
        "seeds": list(seeds),
        "epochs": args.epochs,
        "metrics": operating_point_at_fpr(labels, score, 0.05),
        "runtime_seconds": time.time() - started,
        "independent_test": False,
    }
    write_json(args.output_dir / "memory_poisoning_unified_mlp.json", report)
    np.savez(
        args.output_dir / "memory_poisoning_unified_mlp_scores.npz",
        trial_id=np.asarray([row["trial_id"] for row in rows], dtype=object),
        evaluation=evaluations,
        y_official_final=labels,
        fold=folds,
        last_step_index=last_index,
        score=score,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
