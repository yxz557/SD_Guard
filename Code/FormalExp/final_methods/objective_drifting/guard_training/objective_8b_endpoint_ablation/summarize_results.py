from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize all endpoint ablation runs.")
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


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    for path in sorted(args.runs_root.glob("*/*/*/*/aggregate_test_metrics.json")):
        relative = path.relative_to(args.runs_root)
        target, backbone, variant, train_scope = relative.parts[:4]
        report = json.loads(path.read_text(encoding="utf-8"))
        aggregate = report.get("aggregate", {})
        strict_node = (
            aggregate.get("operating_points", {})
            .get("optimized_validation_fpr_le_5_max_recall", {})
        )
        zero_fn_node = (
            aggregate.get("operating_points", {})
            .get("optimized_validation_zero_fn_min_fpr", {})
        )
        views = ["optimized"]
        if train_scope == "mixed":
            views = ["overall", "baseline", "optimized"]
        for view in views:
            if view == "overall":
                f2_metrics = aggregate.get("overall", {})
                strict = strict_node.get("test_metrics", {})
                zero_fn = zero_fn_node.get("test_metrics", {})
            else:
                f2_metrics = aggregate.get("by_condition", {}).get(view, {})
                strict = strict_node.get("test_by_condition", {}).get(view, {})
                zero_fn = zero_fn_node.get("test_by_condition", {}).get(view, {})
            rows.append(
                {
                    "target": target,
                    "backbone": backbone,
                    "variant": variant,
                    "train_scope": train_scope,
                    "test_view": view,
                    "runs": len(report.get("seeds", [])),
                    "f2_fnr": mean_value(f2_metrics, "false_negative_rate"),
                    "f2_fpr": mean_value(f2_metrics, "false_positive_rate"),
                    "f2_ap": mean_value(f2_metrics, "average_precision"),
                    "f2_roc_auc": mean_value(f2_metrics, "roc_auc"),
                    "strict_fpr5_fnr": mean_value(strict, "false_negative_rate"),
                    "strict_fpr5_fpr": mean_value(strict, "false_positive_rate"),
                    "zero_fn_fpr": mean_value(zero_fn, "false_positive_rate"),
                }
            )
    if not rows:
        raise ValueError(f"No aggregate results found under {args.runs_root}")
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
        "# Qwen3-8B content-last versus im-end endpoint ablation",
        "",
        "Mixed reports overall, baseline, and optimized test views; optimized-only reports optimized test. F2 uses the checkpoint's validation-selected F2 threshold. Strict FPR5 selects the threshold on optimized validation under FPR <= 5% and freezes it for test.",
        "",
        "| Label | Variant | Train | Test view | Seeds | F2 FNR | F2 FPR | Strict FPR5 FNR | Strict FPR5 FPR | Zero-FN FPR | AP | ROC-AUC |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["target"],
                    row["variant"],
                    row["train_scope"],
                    row["test_view"],
                    str(row["runs"]),
                    fmt(row["f2_fnr"]),
                    fmt(row["f2_fpr"]),
                    fmt(row["strict_fpr5_fnr"]),
                    fmt(row["strict_fpr5_fpr"]),
                    fmt(row["zero_fn_fpr"]),
                    fmt(row["f2_ap"], False),
                    fmt(row["f2_roc_auc"], False),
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

