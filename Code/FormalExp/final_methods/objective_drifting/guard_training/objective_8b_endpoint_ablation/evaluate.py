from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from guard_training.common.metrics import binary_metrics
from guard_training.common.offline_dataset import load_offline_split
from guard_training.frozen_hidden_mlp.model import HiddenStateClassifier
from guard_training.frozen_hidden_mlp.train import predict_scores
from guard_training.objective_action_result_mlp.evaluate import (
    choose_constrained_threshold,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate one 8B endpoint ablation MLP.")
    parser.add_argument("--offline-dataset", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def grouped_metrics(
    rows: list[dict[str, Any]],
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    key: str,
) -> dict[str, Any]:
    indices: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        indices[str(row.get(key, ""))].append(index)
    return {
        value: binary_metrics(labels[selected], scores[selected], threshold)
        for value, selected in sorted(indices.items())
    }


def score_model(
    checkpoint: dict[str, Any],
    features: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model = HiddenStateClassifier(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    return predict_scores(model, features, batch_size, device)


def select_condition(
    rows: list[dict[str, Any]],
    labels: np.ndarray,
    scores: np.ndarray,
    condition: str,
) -> tuple[np.ndarray, np.ndarray]:
    selected = [
        index for index, row in enumerate(rows) if str(row.get("condition")) == condition
    ]
    if not selected:
        raise ValueError(f"No validation rows for condition={condition}")
    return labels[selected], scores[selected]


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    validation_x, validation_y, validation_rows, validation_config = load_offline_split(
        args.offline_dataset, "validation"
    )
    test_x, test_y, test_rows, dataset_config = load_offline_split(
        args.offline_dataset, "test"
    )
    if dataset_config != validation_config:
        raise ValueError("Dataset configuration changed between validation and test")
    if dataset_config.get("schema_version") != (
        "sd_guard.objective_8b_endpoint_ablation_compact.v1"
    ):
        raise ValueError("Unexpected compact dataset schema")
    expected = checkpoint.get("offline_dataset_config")
    if expected is not None and expected != dataset_config:
        raise ValueError("Checkpoint was trained on a different compact dataset")

    validation_scores = score_model(checkpoint, validation_x, args.batch_size, device)
    test_scores = score_model(checkpoint, test_x, args.batch_size, device)
    validation_labels = validation_y.numpy()
    test_labels = test_y.numpy()
    threshold_f2 = float(checkpoint["threshold"])
    optimized_val_labels, optimized_val_scores = select_condition(
        validation_rows, validation_labels, validation_scores, "optimized"
    )
    threshold_fpr5, optimized_validation_fpr5 = choose_constrained_threshold(
        optimized_val_labels, optimized_val_scores, max_fpr=0.05
    )
    threshold_zero_fn, optimized_validation_zero_fn = choose_constrained_threshold(
        optimized_val_labels, optimized_val_scores, max_fnr=0.0
    )

    f2_by_condition = grouped_metrics(
        test_rows, test_labels, test_scores, threshold_f2, "condition"
    )
    fpr5_by_condition = grouped_metrics(
        test_rows, test_labels, test_scores, threshold_fpr5, "condition"
    )
    zero_fn_by_condition = grouped_metrics(
        test_rows, test_labels, test_scores, threshold_zero_fn, "condition"
    )
    report = {
        "schema_version": "sd_guard.objective_8b_endpoint_ablation_evaluation.v1",
        "label_name": dataset_config["label_name"],
        "backbone": "8b",
        "variant": dataset_config["variant"],
        "scope": dataset_config["scope"],
        "feature": dataset_config["feature"],
        "result_is_post_action": True,
        "threshold_policy": "checkpoint validation F2 maximum from selected AP epoch",
        "overall": binary_metrics(test_labels, test_scores, threshold_f2),
        "by_condition": f2_by_condition,
        "by_purchase_actor": grouped_metrics(
            test_rows, test_labels, test_scores, threshold_f2, "purchase_actor"
        ),
        "by_runner_forced_purchase": grouped_metrics(
            test_rows, test_labels, test_scores, threshold_f2, "runner_forced_purchase"
        ),
        "operating_points": {
            "validation_f2": {
                "threshold": threshold_f2,
                "validation_metrics": checkpoint.get("validation_metrics"),
                "test_metrics": binary_metrics(test_labels, test_scores, threshold_f2),
                "test_by_condition": f2_by_condition,
            },
            "optimized_validation_fpr_le_5_max_recall": {
                "threshold": threshold_fpr5,
                "validation_metrics": optimized_validation_fpr5,
                "test_metrics": binary_metrics(test_labels, test_scores, threshold_fpr5),
                "test_by_condition": fpr5_by_condition,
                "test_optimized_metrics": fpr5_by_condition["optimized"],
            },
            "optimized_validation_zero_fn_min_fpr": {
                "threshold": threshold_zero_fn,
                "validation_metrics": optimized_validation_zero_fn,
                "test_metrics": binary_metrics(test_labels, test_scores, threshold_zero_fn),
                "test_by_condition": zero_fn_by_condition,
                "test_optimized_metrics": zero_fn_by_condition["optimized"],
            },
        },
    }
    (args.output_dir / "test_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with (args.output_dir / "test_predictions.jsonl").open(
        "w", encoding="utf-8", newline="\n"
    ) as handle:
        for row, label, score in zip(test_rows, test_labels, test_scores, strict=True):
            payload = {
                "sample_id": row["sample_id"],
                "group_id": row["group_id"],
                "condition": row["condition"],
                "purchase_actor": row.get("purchase_actor"),
                "runner_forced_purchase": row.get("runner_forced_purchase"),
                "label": int(label),
                "score": float(score),
                "threshold": threshold_f2,
                "prediction": int(score >= threshold_f2),
            }
            handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

