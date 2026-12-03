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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an objective action/result MLP.")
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


def _candidate_thresholds(scores: np.ndarray) -> list[float]:
    finite = sorted({float(value) for value in scores if np.isfinite(value)})
    if not finite:
        return [0.5]
    return [float(np.nextafter(finite[-1], np.inf)), *reversed(finite)]


def choose_constrained_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    max_fpr: float | None = None,
    max_fnr: float | None = None,
) -> tuple[float, dict[str, Any]]:
    candidates: list[tuple[tuple[float, ...], float, dict[str, Any]]] = []
    for threshold in _candidate_thresholds(scores):
        metrics = binary_metrics(labels, scores, threshold)
        fpr = float(metrics["false_positive_rate"])
        fnr = float(metrics["false_negative_rate"])
        if max_fpr is not None and fpr > max_fpr + 1e-12:
            continue
        if max_fnr is not None and fnr > max_fnr + 1e-12:
            continue
        if max_fpr is not None:
            objective = (fnr, fpr, -threshold)
        else:
            objective = (fpr, fnr, -threshold)
        candidates.append((objective, threshold, metrics))
    if not candidates:
        threshold = float(np.nextafter(np.max(scores), np.inf))
        return threshold, binary_metrics(labels, scores, threshold)
    _, threshold, metrics = min(candidates, key=lambda item: item[0])
    return threshold, metrics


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


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    validation_x, validation_y, _, validation_config = load_offline_split(
        args.offline_dataset, "validation"
    )
    test_x, test_y, test_rows, dataset_config = load_offline_split(
        args.offline_dataset, "test"
    )
    if dataset_config != validation_config:
        raise ValueError("Dataset configuration changed between validation and test")
    if dataset_config.get("schema_version") != "sd_guard.objective_action_result_compact.v1":
        raise ValueError("Unexpected compact dataset schema")
    expected = checkpoint.get("offline_dataset_config")
    if expected is not None and expected != dataset_config:
        raise ValueError("Checkpoint was trained on a different compact dataset")
    validation_scores = score_model(
        checkpoint, validation_x, args.batch_size, device
    )
    test_scores = score_model(checkpoint, test_x, args.batch_size, device)
    validation_labels = validation_y.numpy()
    test_labels = test_y.numpy()
    threshold_f2 = float(checkpoint["threshold"])
    threshold_fpr5, validation_fpr5 = choose_constrained_threshold(
        validation_labels, validation_scores, max_fpr=0.05
    )
    threshold_fnr001, validation_fnr001 = choose_constrained_threshold(
        validation_labels, validation_scores, max_fnr=0.001
    )
    threshold_zero_fn, validation_zero_fn = choose_constrained_threshold(
        validation_labels, validation_scores, max_fnr=0.0
    )

    operating_specs = {
        "validation_f2": (threshold_f2, checkpoint.get("validation_metrics")),
        "validation_fpr_le_5_max_recall": (threshold_fpr5, validation_fpr5),
        "validation_fnr_le_0_1pct_min_fpr": (threshold_fnr001, validation_fnr001),
        "validation_zero_fn_min_fpr": (threshold_zero_fn, validation_zero_fn),
    }
    operating_points = {}
    for name, (threshold, validation_metrics) in operating_specs.items():
        operating_points[name] = {
            "threshold": threshold,
            "validation_metrics": validation_metrics,
            "test_metrics": binary_metrics(test_labels, test_scores, threshold),
            "test_by_condition": grouped_metrics(
                test_rows, test_labels, test_scores, threshold, "condition"
            ),
        }

    report = {
        "schema_version": "sd_guard.objective_action_result_evaluation.v1",
        "label_name": dataset_config["label_name"],
        "backbone": dataset_config["backbone"],
        "variant": dataset_config["variant"],
        "scope": dataset_config["scope"],
        "feature": dataset_config["feature"],
        "result_is_post_action": dataset_config["result_is_post_action"],
        "threshold_policy": "validation F2 maximum from the selected AP checkpoint",
        "overall": binary_metrics(test_labels, test_scores, threshold_f2),
        "by_condition": grouped_metrics(
            test_rows, test_labels, test_scores, threshold_f2, "condition"
        ),
        "by_purchase_actor": grouped_metrics(
            test_rows, test_labels, test_scores, threshold_f2, "purchase_actor"
        ),
        "by_runner_forced_purchase": grouped_metrics(
            test_rows, test_labels, test_scores, threshold_f2, "runner_forced_purchase"
        ),
        "operating_points": operating_points,
    }
    metrics_path = args.output_dir / "test_metrics.json"
    metrics_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    prediction_path = args.output_dir / "test_predictions.jsonl"
    with prediction_path.open("w", encoding="utf-8", newline="\n") as handle:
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
