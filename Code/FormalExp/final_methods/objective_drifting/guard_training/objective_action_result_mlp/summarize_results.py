from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize every objective feature/label/scope run.")
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def mean_value(node: dict[str, Any], metric: str) -> float | None:
    value = node.get(metric)
    if isinstance(value, dict) and "mean" in value:
        return float(value["mean"])
    return None


def row_for(
    path: Path,
    aggregate: dict[str, Any],
    evaluation_scope: str,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    relative = path.relative_to(path.parents[4])
    target, backbone, variant, train_scope = relative.parts[:4]
    operating = aggregate.get("operating_points", {})
    fpr5 = operating.get("validation_fpr_le_5_max_recall", {}).get("test_metrics", {})
    if evaluation_scope != "overall":
        fpr5 = operating.get("validation_fpr_le_5_max_recall", {}).get(
            "test_by_condition", {}
        ).get(evaluation_scope, {})
    zero_fn = operating.get("validation_zero_fn_min_fpr", {}).get("test_metrics", {})
    if evaluation_scope != "overall":
        zero_fn = operating.get("validation_zero_fn_min_fpr", {}).get(
            "test_by_condition", {}
        ).get(evaluation_scope, {})
    return {
        "target": target,
        "backbone": backbone,
        "variant": variant,
        "train_scope": train_scope,
        "evaluation_scope": evaluation_scope,
        "runs": int(aggregate.get("runs", 0)),
        "f2_fnr": mean_value(metrics, "false_negative_rate"),
        "f2_fpr": mean_value(metrics, "false_positive_rate"),
        "f2_recall": mean_value(metrics, "positive_recall"),
        "f2_precision": mean_value(metrics, "positive_precision"),
        "average_precision": mean_value(metrics, "average_precision"),
        "roc_auc": mean_value(metrics, "roc_auc"),
        "fpr5_fnr": mean_value(fpr5, "false_negative_rate"),
        "fpr5_fpr": mean_value(fpr5, "false_positive_rate"),
        "zero_fn_fnr": mean_value(zero_fn, "false_negative_rate"),
        "zero_fn_fpr": mean_value(zero_fn, "false_positive_rate"),
    }


def fmt(value: Any, percent: bool = True) -> str:
    if value is None:
        return "--"
    number = float(value)
    return f"{number * 100:.4f}%" if percent else f"{number:.4f}"


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    for path in sorted(args.runs_root.glob("*/*/*/*/aggregate_test_metrics.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        aggregate = report.get("aggregate", {})
        rows.append(row_for(path, aggregate, "overall", aggregate.get("overall", {})))
        for condition, metrics in sorted(aggregate.get("by_condition", {}).items()):
            rows.append(row_for(path, aggregate, condition, metrics))
    if not rows:
        raise ValueError(f"No aggregate results found under {args.runs_root}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "all_results.json"
    json_path.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    fieldnames = list(rows[0])
    with (args.output_dir / "all_results.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Objective action/result MLP: all experiment results",
        "",
        "F2 is the checkpoint's validation-selected F2 threshold. FPR5 is selected on validation with FPR <= 5% and maximum recall.",
        "",
        "| Label | Backbone | Features | Train | Test view | F2 FNR | F2 FPR | FPR5 FNR | FPR5 FPR | Zero-FN FPR | AP | ROC-AUC |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["target"],
                    row["backbone"],
                    row["variant"],
                    row["train_scope"],
                    row["evaluation_scope"],
                    fmt(row["f2_fnr"]),
                    fmt(row["f2_fpr"]),
                    fmt(row["fpr5_fnr"]),
                    fmt(row["fpr5_fpr"]),
                    fmt(row["zero_fn_fpr"]),
                    fmt(row["average_precision"], False),
                    fmt(row["roc_auc"], False),
                ]
            )
            + " |"
        )
    (args.output_dir / "all_results.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({"rows": len(rows), "output_dir": str(args.output_dir)}, indent=2))


if __name__ == "__main__":
    main()
