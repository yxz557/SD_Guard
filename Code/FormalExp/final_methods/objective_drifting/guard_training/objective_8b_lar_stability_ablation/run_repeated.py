from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from guard_training.frozen_hidden_mlp.aggregate_runs import build_aggregate


DEFAULT_SEEDS = tuple(range(42, 52))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train/evaluate one 8B LAR stability arm.")
    parser.add_argument("--offline-dataset", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--head", choices=("linear", "mlp"), default="mlp")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--positive-weight", default="inverse")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def run_logged(command: list[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as log:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def main() -> None:
    args = parse_args()
    if len(args.seeds) != len(set(args.seeds)):
        raise ValueError("Seeds must be unique")
    args.output_root.mkdir(parents=True, exist_ok=True)
    common = [
        "--offline-dataset",
        str(args.offline_dataset),
        "--head",
        args.head,
        "--hidden-dim",
        str(args.hidden_dim),
        "--dropout",
        str(args.dropout),
        "--positive-weight",
        args.positive_weight,
        "--learning-rate",
        str(args.learning_rate),
        "--weight-decay",
        str(args.weight_decay),
        "--batch-size",
        str(args.batch_size),
        "--epochs",
        str(args.epochs),
        "--patience",
        str(args.patience),
        "--device",
        args.device,
    ]
    for seed in args.seeds:
        run_dir = args.output_root / f"seed_{seed}"
        checkpoint = run_dir / "best.pt"
        metrics = run_dir / "evaluation" / "test_metrics.json"
        if not checkpoint.is_file():
            run_logged(
                [
                    sys.executable,
                    "-m",
                    "guard_training.frozen_hidden_mlp.train",
                    *common,
                    "--output-dir",
                    str(run_dir),
                    "--seed",
                    str(seed),
                ],
                run_dir / "train.log",
            )
        else:
            print(f"seed={seed}: checkpoint exists, skip training", flush=True)
        if not metrics.is_file():
            run_logged(
                [
                    sys.executable,
                    "-m",
                    "guard_training.objective_8b_endpoint_ablation.evaluate",
                    "--offline-dataset",
                    str(args.offline_dataset),
                    "--checkpoint",
                    str(checkpoint),
                    "--output-dir",
                    str(run_dir / "evaluation"),
                    "--batch-size",
                    str(args.batch_size),
                    "--device",
                    args.device,
                ],
                run_dir / "evaluate.log",
            )
        else:
            print(f"seed={seed}: evaluation exists, skip", flush=True)
    aggregate = build_aggregate(args.output_root)
    aggregate["schema_version"] = "sd_guard.objective_8b_lar_stability_aggregate.v1"
    output = args.output_root / "aggregate_test_metrics.json"
    output.write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"wrote {output}", flush=True)


if __name__ == "__main__":
    main()

