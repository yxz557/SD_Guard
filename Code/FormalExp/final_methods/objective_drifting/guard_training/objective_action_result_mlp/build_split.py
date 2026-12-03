from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .data import make_pair_split, read_jsonl, summarize_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build one dual-label pair-disjoint 8:1:1 split.")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20261123)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.labels)
    ratios = (args.train_ratio, args.validation_ratio, args.test_ratio)
    assignment = make_pair_split(rows, ratios, args.seed)
    output_rows = []
    for row in rows:
        output = dict(row)
        output["split"] = assignment[str(row["group_id"])]
        output_rows.append(output)
    output_rows.sort(
        key=lambda row: (str(row["split"]), str(row["group_id"]), str(row["condition"]))
    )
    summary = {
        "schema_version": "sd_guard.objective_dual_pair_split.v1",
        "labels": str(args.labels.resolve()),
        "seed": args.seed,
        "ratios": dict(zip(("train", "validation", "test"), ratios, strict=True)),
        "stratification": "baseline/optimized patterns for both target labels",
        "splits": {
            split: summarize_rows(row for row in output_rows if row["split"] == split)
            for split in ("train", "validation", "test")
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in output_rows:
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
