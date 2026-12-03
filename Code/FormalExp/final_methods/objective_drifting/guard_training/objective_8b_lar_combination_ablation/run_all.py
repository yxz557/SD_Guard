from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from guard_training.objective_action_result_mlp.data import BUDGET_LABEL, RELATIVE_LABEL


DEFAULT_SEEDS = tuple(range(42, 52))
TARGETS = (RELATIVE_LABEL, BUDGET_LABEL)
SCOPES = ("mixed", "optimized_only")


@dataclass(frozen=True)
class Cell:
    name: str
    head: str
    positive_weight: str
    result_structure: str
    dataset_variant: str
    source_experiment: str | None = None


ALL_CELLS = (
    Cell(
        "mlp_inverse_mean",
        "mlp",
        "inverse",
        "mean",
        "lar_mean",
        "reference_mlp_inverse",
    ),
    Cell(
        "linear_inverse_mean",
        "linear",
        "inverse",
        "mean",
        "lar_mean",
        "linear_inverse",
    ),
    Cell(
        "mlp_none_mean",
        "mlp",
        "none",
        "mean",
        "lar_mean",
        "mlp_unweighted",
    ),
    Cell(
        "mlp_inverse_final",
        "mlp",
        "inverse",
        "final",
        "lar_final_result",
        "final_result",
    ),
    Cell("linear_none_mean", "linear", "none", "mean", "lar_mean"),
    Cell("mlp_none_final", "mlp", "none", "final", "lar_final_result"),
    Cell(
        "linear_inverse_final",
        "linear",
        "inverse",
        "final",
        "lar_final_result",
    ),
    Cell("linear_none_final", "linear", "none", "final", "lar_final_result"),
)
NEW_CELLS = tuple(cell for cell in ALL_CELLS if cell.source_experiment is None)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the missing cells of the 2x2x2 8B LAR factorial ablation."
    )
    parser.add_argument("--offline-root", type=Path, required=True)
    parser.add_argument("--single-runs-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def run_logged(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("\n$ " + " ".join(command), flush=True)
    with log_path.open("w", encoding="utf-8", newline="\n") as log:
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


def write_json_once(path: Path, payload: dict) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.is_file():
        if path.read_text(encoding="utf-8") != serialized:
            raise ValueError(f"Existing configuration differs: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(serialized, encoding="utf-8", newline="\n")


def validate_reused_cells(single_runs_root: Path, seeds: tuple[int, ...]) -> None:
    missing: list[str] = []
    for target in TARGETS:
        for cell in ALL_CELLS:
            if cell.source_experiment is None:
                continue
            for scope in SCOPES:
                root = single_runs_root / target / cell.source_experiment / scope
                for seed in seeds:
                    path = root / f"seed_{seed}" / "evaluation" / "test_metrics.json"
                    if not path.is_file():
                        missing.append(str(path))
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} reused single-factor evaluations; examples={missing[:5]}"
        )


def main() -> None:
    args = parse_args()
    seeds = tuple(args.seeds)
    if len(seeds) != len(set(seeds)):
        raise ValueError("Seeds must be unique")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    logs = output_root / "pipeline_logs"
    validate_reused_cells(args.single_runs_root, seeds)
    runs_root = output_root / "runs"
    family_count = 0
    for target in TARGETS:
        for cell in NEW_CELLS:
            for scope in SCOPES:
                family_count += 1
                dataset = args.offline_root / target / "8b" / cell.dataset_variant / scope
                if not (dataset / "dataset_config.json").is_file():
                    raise FileNotFoundError(dataset / "dataset_config.json")
                experiment_root = runs_root / target / cell.name / scope
                payload = {
                    **asdict(cell),
                    "target": target,
                    "scope": scope,
                    "offline_dataset": str(dataset.resolve()),
                    "seeds": list(seeds),
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "learning_rate": args.learning_rate,
                    "weight_decay": args.weight_decay,
                    "batch_size": args.batch_size,
                    "epochs": args.epochs,
                    "patience": args.patience,
                }
                write_json_once(experiment_root / "experiment_config.json", payload)
                run_logged(
                    [
                        sys.executable,
                        "-m",
                        "guard_training.objective_8b_lar_stability_ablation.run_repeated",
                        "--offline-dataset",
                        str(dataset),
                        "--output-root",
                        str(experiment_root),
                        "--seeds",
                        *(str(seed) for seed in seeds),
                        "--head",
                        cell.head,
                        "--hidden-dim",
                        str(args.hidden_dim),
                        "--dropout",
                        str(args.dropout),
                        "--positive-weight",
                        cell.positive_weight,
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
                    ],
                    logs / target / cell.name / f"{scope}.log",
                )

    final_dir = output_root / "final_summary"
    run_logged(
        [
            sys.executable,
            "-m",
            "guard_training.objective_8b_lar_combination_ablation.summarize_results",
            "--new-runs-root",
            str(runs_root),
            "--single-runs-root",
            str(args.single_runs_root),
            "--output-dir",
            str(final_dir),
        ],
        logs / "99_summarize.log",
    )
    status = {
        "schema_version": "sd_guard.objective_8b_lar_combination_complete.v1",
        "all_cells": [asdict(cell) for cell in ALL_CELLS],
        "new_cells": [asdict(cell) for cell in NEW_CELLS],
        "new_experiment_families": family_count,
        "seeds": list(seeds),
        "new_training_runs": family_count * len(seeds),
        "reused_training_runs": (len(ALL_CELLS) - len(NEW_CELLS))
        * len(TARGETS)
        * len(SCOPES)
        * len(seeds),
        "requires_model_forward": False,
        "final_summary": str(final_dir / "all_results.md"),
    }
    (output_root / "PIPELINE_COMPLETE.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(status, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

