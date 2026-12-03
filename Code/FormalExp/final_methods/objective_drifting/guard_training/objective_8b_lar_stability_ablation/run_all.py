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
class Experiment:
    name: str
    category: str
    dataset_variant: str
    head: str = "mlp"
    positive_weight: str = "inverse"


EXPERIMENTS = (
    Experiment("reference_mlp_inverse", "reference", "lar_mean"),
    Experiment("linear_inverse", "A_head", "lar_mean", head="linear"),
    Experiment("sketch_4096", "B_dimension", "lar_sketch_4096"),
    Experiment("sketch_2048", "B_dimension", "lar_sketch_2048"),
    Experiment("sketch_512", "B_dimension", "lar_sketch_512"),
    Experiment(
        "mlp_sqrt_inverse", "C_class_weight", "lar_mean", positive_weight="sqrt_inverse"
    ),
    Experiment("mlp_unweighted", "C_class_weight", "lar_mean", positive_weight="none"),
    Experiment("final_result", "D_result_structure", "lar_final_result"),
    Experiment(
        "final_action_result", "D_result_structure", "lar_final_action_result"
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all four Qwen3-8B LAR stability diagnostics in one command."
    )
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--storage-dtype", default="float16")
    parser.add_argument("--sketch-seed", type=int, default=20261125)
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


def main() -> None:
    args = parse_args()
    if len(args.seeds) != len(set(args.seeds)):
        raise ValueError("Seeds must be unique")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    logs = output_root / "pipeline_logs"
    offline_root = output_root / "offline"
    build_report = offline_root / "build_report.json"
    if not build_report.is_file():
        run_logged(
            [
                sys.executable,
                "-m",
                "guard_training.objective_8b_lar_stability_ablation.build_datasets",
                "--feature-root",
                str(args.feature_root),
                "--split-manifest",
                str(args.split_manifest),
                "--output-root",
                str(offline_root),
                "--storage-dtype",
                args.storage_dtype,
                "--sketch-seed",
                str(args.sketch_seed),
            ],
            logs / "01_build_datasets.log",
        )
    else:
        print(f"offline datasets exist, skip: {offline_root}", flush=True)

    runs_root = output_root / "runs"
    family_count = 0
    for target in TARGETS:
        for experiment in EXPERIMENTS:
            for scope in SCOPES:
                family_count += 1
                dataset = offline_root / target / "8b" / experiment.dataset_variant / scope
                if not (dataset / "dataset_config.json").is_file():
                    raise FileNotFoundError(dataset / "dataset_config.json")
                experiment_root = runs_root / target / experiment.name / scope
                experiment_payload = {
                    **asdict(experiment),
                    "target": target,
                    "scope": scope,
                    "offline_dataset": str(dataset),
                    "seeds": list(args.seeds),
                    "hidden_dim": args.hidden_dim,
                    "dropout": args.dropout,
                    "learning_rate": args.learning_rate,
                    "weight_decay": args.weight_decay,
                    "batch_size": args.batch_size,
                    "epochs": args.epochs,
                    "patience": args.patience,
                }
                write_json_once(experiment_root / "experiment_config.json", experiment_payload)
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
                        *(str(seed) for seed in args.seeds),
                        "--head",
                        experiment.head,
                        "--hidden-dim",
                        str(args.hidden_dim),
                        "--dropout",
                        str(args.dropout),
                        "--positive-weight",
                        experiment.positive_weight,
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
                    logs / "experiments" / target / experiment.name / f"{scope}.log",
                )

    final_dir = output_root / "final_summary"
    run_logged(
        [
            sys.executable,
            "-m",
            "guard_training.objective_8b_lar_stability_ablation.summarize_results",
            "--runs-root",
            str(runs_root),
            "--output-dir",
            str(final_dir),
        ],
        logs / "99_summarize.log",
    )
    status = {
        "schema_version": "sd_guard.objective_8b_lar_stability_complete.v1",
        "experiment_definitions": [asdict(experiment) for experiment in EXPERIMENTS],
        "experiment_families": family_count,
        "seeds": list(args.seeds),
        "total_training_runs": family_count * len(args.seeds),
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

