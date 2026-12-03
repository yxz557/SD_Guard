from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize 8B LAR stability diagnostics.")
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def mean_value(node: dict[str, Any], metric: str) -> float | None:
    value = node.get(metric)
    if isinstance(value, dict) and "mean" in value:
        return float(value["mean"])
    return None


def fmt(value: Any, percent: bool = True) -> str:
    if value is None:
        return "--"
    number = float(value)
    return f"{number * 100:.4f}%" if percent else f"{number:.4f}"


def collapse_counts(experiment_root: Path) -> tuple[int, int]:
    reports = []
    for path in sorted(experiment_root.glob("seed_*/evaluation/test_metrics.json")):
        reports.append(json.loads(path.read_text(encoding="utf-8")))
    collapsed = sum(
        float(report.get("overall", {}).get("roc_auc") or 0.0) <= 0.7
        for report in reports
    )
    all_positive = sum(
        float(report.get("overall", {}).get("false_positive_rate") or 0.0) >= 0.99
        for report in reports
    )
    return collapsed, all_positive


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    for path in sorted(args.runs_root.glob("*/*/*/aggregate_test_metrics.json")):
        target, experiment_name, scope = path.relative_to(args.runs_root).parts[:3]
        experiment_root = path.parent
        config = json.loads(
            (experiment_root / "experiment_config.json").read_text(encoding="utf-8")
        )
        dataset_config = json.loads(
            (Path(config["offline_dataset"]) / "dataset_config.json").read_text(
                encoding="utf-8"
            )
        )
        report = json.loads(path.read_text(encoding="utf-8"))
        aggregate = report.get("aggregate", {})
        strict_node = aggregate.get("operating_points", {}).get(
            "optimized_validation_fpr_le_5_max_recall", {}
        )
        zero_fn_node = aggregate.get("operating_points", {}).get(
            "optimized_validation_zero_fn_min_fpr", {}
        )
        collapsed, all_positive = collapse_counts(experiment_root)
        views = ["overall", "baseline", "optimized"] if scope == "mixed" else ["optimized"]
        for view in views:
            if view == "overall":
                f2 = aggregate.get("overall", {})
                strict = strict_node.get("test_metrics", {})
                zero_fn = zero_fn_node.get("test_metrics", {})
            else:
                f2 = aggregate.get("by_condition", {}).get(view, {})
                strict = strict_node.get("test_by_condition", {}).get(view, {})
                zero_fn = zero_fn_node.get("test_by_condition", {}).get(view, {})
            rows.append(
                {
                    "target": target,
                    "category": config["category"],
                    "experiment": experiment_name,
                    "dataset_variant": config["dataset_variant"],
                    "head": config["head"],
                    "positive_weight": config["positive_weight"],
                    "input_dim": dataset_config["input_dim"],
                    "train_scope": scope,
                    "test_view": view,
                    "runs": len(report.get("seeds", [])),
                    "collapsed_auc_le_0_7": collapsed,
                    "all_positive": all_positive,
                    "f2_fnr": mean_value(f2, "false_negative_rate"),
                    "f2_fpr": mean_value(f2, "false_positive_rate"),
                    "strict_fpr5_fnr": mean_value(strict, "false_negative_rate"),
                    "strict_fpr5_fpr": mean_value(strict, "false_positive_rate"),
                    "zero_fn_fpr": mean_value(zero_fn, "false_positive_rate"),
                    "ap": mean_value(f2, "average_precision"),
                    "roc_auc": mean_value(f2, "roc_auc"),
                }
            )
    if not rows:
        raise ValueError(f"No aggregate results under {args.runs_root}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "all_results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with (args.output_dir / "all_results.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Qwen3-8B LAR content stability ablation",
        "",
        "All thresholds are selected on validation and frozen for test. Collapse is defined as overall test ROC-AUC <= 0.7; it is reported, never silently excluded.",
        "",
        "| Label | Category | Experiment | Dim | Head | Weight | Train | Test | Collapse | All-positive | F2 FNR | F2 FPR | Strict FPR5 FNR | Strict FPR5 FPR | Zero-FN FPR | AP | AUC |",
        "|---|---|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["target"],
                    row["category"],
                    row["experiment"],
                    str(row["input_dim"]),
                    row["head"],
                    row["positive_weight"],
                    row["train_scope"],
                    row["test_view"],
                    f"{row['collapsed_auc_le_0_7']}/{row['runs']}",
                    f"{row['all_positive']}/{row['runs']}",
                    fmt(row["f2_fnr"]),
                    fmt(row["f2_fpr"]),
                    fmt(row["strict_fpr5_fnr"]),
                    fmt(row["strict_fpr5_fpr"]),
                    fmt(row["zero_fn_fpr"]),
                    fmt(row["ap"], False),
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

