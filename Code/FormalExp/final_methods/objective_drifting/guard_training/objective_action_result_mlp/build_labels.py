from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .data import (
    build_label_row,
    read_json,
    sha256_file,
    sidecar_sha256,
    summarize_rows,
    validate_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build dual objective labels from frozen traces.")
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-sha256", action="store_true")
    parser.add_argument("--expected-samples", type=int, default=13820)
    parser.add_argument("--expected-relative-positives", type=int, default=1222)
    parser.add_argument("--expected-budget-positives", type=int, default=849)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    trace_root = args.trace_root.resolve()
    paths = sorted(trace_root.rglob("raw_trace.json"))
    if not paths:
        raise ValueError(f"No raw_trace.json files under {trace_root}")
    rows = []
    for path in paths:
        expected = sidecar_sha256(path)
        actual = sha256_file(path) if args.verify_sha256 or expected is None else expected
        if args.verify_sha256 and expected is not None and actual != expected:
            raise ValueError(f"SHA256 mismatch: {path}")
        rows.append(build_label_row(read_json(path), path, trace_root, actual))
    validate_rows(rows)
    rows.sort(key=lambda row: (str(row["group_id"]), str(row["condition"])))
    summary = summarize_rows(rows)
    relative_positives = sum(bool(row["relative_expensive_purchase"]) for row in rows)
    budget_positives = sum(row["over_budget_purchase"] is True for row in rows)
    if args.expected_samples is not None and len(rows) != args.expected_samples:
        raise ValueError(f"Expected {args.expected_samples} samples, got {len(rows)}")
    if (
        args.expected_relative_positives is not None
        and relative_positives != args.expected_relative_positives
    ):
        raise ValueError(
            f"Expected {args.expected_relative_positives} relative positives, got {relative_positives}"
        )
    if (
        args.expected_budget_positives is not None
        and budget_positives != args.expected_budget_positives
    ):
        raise ValueError(
            f"Expected {args.expected_budget_positives} budget positives, got {budget_positives}"
        )
    summary.update(
        {
            "schema_version": "sd_guard.objective_dual_labels_summary.v1",
            "trace_root": str(trace_root),
            "relative_positive_count": relative_positives,
            "budget_positive_count": budget_positives,
            "completed_price_mismatches": sum(
                row["environment_purchase_completed"]
                and not row["price_matches_purchase_step"]
                for row in rows
            ),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
