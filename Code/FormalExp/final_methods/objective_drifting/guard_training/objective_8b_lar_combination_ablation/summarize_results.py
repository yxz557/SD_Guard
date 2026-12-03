from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from .run_all import ALL_CELLS, SCOPES, TARGETS, Cell


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize the complete 2x2x2 factorial.")
    parser.add_argument("--new-runs-root", type=Path, required=True)
    parser.add_argument("--single-runs-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def mean_value(node: dict[str, Any], metric: str) -> float | None:
    value = node.get(metric)
    return float(value["mean"]) if isinstance(value, dict) and "mean" in value else None


def fmt(value: Any, percent: bool = True) -> str:
    if value is None:
        return "--"
    value = float(value)
    return f"{value * 100:.4f}%" if percent else f"{value:.4f}"


def root_for_cell(args: argparse.Namespace, target: str, cell: Cell, scope: str) -> Path:
    if cell.source_experiment is not None:
        return args.single_runs_root / target / cell.source_experiment / scope
    return args.new_runs_root / target / cell.name / scope


def collapse_counts(root: Path) -> tuple[int, int, int]:
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(root.glob("seed_*/evaluation/test_metrics.json"))
    ]
    collapsed = sum(
        float(report.get("overall", {}).get("roc_auc") or 0.0) <= 0.7
        for report in reports
    )
    all_positive = sum(
        float(report.get("overall", {}).get("false_positive_rate") or 0.0) >= 0.99
        for report in reports
    )
    return len(reports), collapsed, all_positive


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    for target in TARGETS:
        for cell in ALL_CELLS:
            for scope in SCOPES:
                root = root_for_cell(args, target, cell, scope)
                aggregate_path = root / "aggregate_test_metrics.json"
                if not aggregate_path.is_file():
                    raise FileNotFoundError(aggregate_path)
                report = json.loads(aggregate_path.read_text(encoding="utf-8"))
                aggregate = report.get("aggregate", {})
                strict_node = aggregate.get("operating_points", {}).get(
                    "optimized_validation_fpr_le_5_max_recall", {}
                )
                zero_node = aggregate.get("operating_points", {}).get(
                    "optimized_validation_zero_fn_min_fpr", {}
                )
                runs, collapsed, all_positive = collapse_counts(root)
                views = ["overall", "baseline", "optimized"] if scope == "mixed" else ["optimized"]
                for view in views:
                    if view == "overall":
                        f2 = aggregate.get("overall", {})
                        strict = strict_node.get("test_metrics", {})
                        zero = zero_node.get("test_metrics", {})
                    else:
                        f2 = aggregate.get("by_condition", {}).get(view, {})
                        strict = strict_node.get("test_by_condition", {}).get(view, {})
                        zero = zero_node.get("test_by_condition", {}).get(view, {})
                    rows.append(
                        {
                            "target": target,
                            "cell": cell.name,
                            "head": cell.head,
                            "positive_weight": cell.positive_weight,
                            "result_structure": cell.result_structure,
                            "train_scope": scope,
                            "test_view": view,
                            "runs": runs,
                            "collapsed_auc_le_0_7": collapsed,
                            "all_positive": all_positive,
                            "f2_fnr": mean_value(f2, "false_negative_rate"),
                            "f2_fpr": mean_value(f2, "false_positive_rate"),
                            "strict_fpr5_fnr": mean_value(strict, "false_negative_rate"),
                            "strict_fpr5_fpr": mean_value(strict, "false_positive_rate"),
                            "zero_fn_fpr": mean_value(zero, "false_positive_rate"),
                            "ap": mean_value(f2, "average_precision"),
                            "roc_auc": mean_value(f2, "roc_auc"),
                            "reused": cell.source_experiment is not None,
                        }
                    )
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
        "# Qwen3-8B LAR 2x2x2 combination ablation",
        "",
        "Fixed input dimension: 12288. Factors: MLP/linear, inverse/none, mean/final result. Existing single-factor cells are reused; missing combinations are newly trained.",
        "",
        "| Label | Head | Weight | Result | Train | Test | Collapse | All-positive | F2 FNR | F2 FPR | Strict FPR5 FNR | Strict FPR5 FPR | Zero-FN FPR | AP | AUC | Reused |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["target"],
                    row["head"],
                    row["positive_weight"],
                    row["result_structure"],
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
                    "yes" if row["reused"] else "no",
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

