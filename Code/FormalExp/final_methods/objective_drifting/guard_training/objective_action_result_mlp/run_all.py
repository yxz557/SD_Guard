from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from .build_offline_datasets import SCOPES, TARGETS, VARIANTS


DEFAULT_SEEDS = tuple(range(42, 52))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "One-command dual-label 4B/8B objective feature extraction, compact dataset "
            "construction, 10-seed training, evaluation, and final comparison."
        )
    )
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-4b", required=True)
    parser.add_argument("--model-8b", required=True)
    parser.add_argument("--split-seed", type=int, default=20261123)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--model-dtype", default="bfloat16")
    parser.add_argument("--storage-dtype", default="float16")
    parser.add_argument("--feature-shard-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--positive-weight", default="inverse")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--verify-sha256", action="store_true")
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


def line_count(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def feature_count(root: Path) -> int:
    return sum(line_count(path) for path in (root / "features").glob("shard_*.jsonl"))


def main() -> None:
    args = parse_args()
    if len(args.seeds) != len(set(args.seeds)):
        raise ValueError("Training seeds must be unique")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    logs = output_root / "pipeline_logs"
    labels = output_root / "manifests" / "objective_dual_labels.jsonl"
    split = output_root / "manifests" / "split_manifest.jsonl"
    labels.parent.mkdir(parents=True, exist_ok=True)

    if not labels.is_file():
        command = [
            sys.executable,
            "-m",
            "guard_training.objective_action_result_mlp.build_labels",
            "--trace-root",
            str(args.trace_root),
            "--output",
            str(labels),
        ]
        if args.verify_sha256:
            command.append("--verify-sha256")
        run_logged(command, logs / "01_build_labels.log")
    else:
        print(f"labels exist, skip: {labels}")
    expected_samples = line_count(labels)
    if expected_samples != 13820:
        raise ValueError(f"Expected 13820 label rows, got {expected_samples}")

    if not split.is_file():
        run_logged(
            [
                sys.executable,
                "-m",
                "guard_training.objective_action_result_mlp.build_split",
                "--labels",
                str(labels),
                "--output",
                str(split),
                "--seed",
                str(args.split_seed),
            ],
            logs / "02_build_split.log",
        )
    else:
        print(f"split exists, skip: {split}")
    if line_count(split) != expected_samples:
        raise ValueError("Split manifest row count differs from labels")

    feature_roots = {
        "4b": output_root / "features" / "qwen3_4b",
        "8b": output_root / "features" / "qwen3_8b",
    }
    model_paths = {"4b": args.model_4b, "8b": args.model_8b}
    for order, backbone in enumerate(("4b", "8b"), start=3):
        feature_root = feature_roots[backbone]
        if feature_count(feature_root) != expected_samples:
            command = [
                sys.executable,
                "-m",
                "guard_training.objective_action_result_mlp.extract_features",
                "--trace-root",
                str(args.trace_root),
                "--split-manifest",
                str(split),
                "--output-dir",
                str(feature_root),
                "--backbone",
                backbone,
                "--model-path",
                model_paths[backbone],
                "--device",
                args.device,
                "--attn-implementation",
                args.attn_implementation,
                "--model-dtype",
                args.model_dtype,
                "--storage-dtype",
                args.storage_dtype,
                "--shard-size",
                str(args.feature_shard_size),
            ]
            if args.verify_sha256:
                command.append("--verify-sha256")
            run_logged(command, logs / f"0{order}_extract_{backbone}.log")
        else:
            print(f"{backbone} features complete, skip extraction")
        actual = feature_count(feature_root)
        if actual != expected_samples:
            raise ValueError(
                f"{backbone} feature extraction incomplete: {actual}/{expected_samples}"
            )

    offline_roots = {
        "4b": output_root / "offline" / "from_4b",
        "8b": output_root / "offline" / "from_8b",
    }
    for order, backbone in enumerate(("4b", "8b"), start=5):
        offline_root = offline_roots[backbone]
        if not (offline_root / "build_report.json").is_file():
            run_logged(
                [
                    sys.executable,
                    "-m",
                    "guard_training.objective_action_result_mlp.build_offline_datasets",
                    "--feature-root",
                    str(feature_roots[backbone]),
                    "--split-manifest",
                    str(split),
                    "--output-root",
                    str(offline_root),
                    "--backbone",
                    backbone,
                    "--storage-dtype",
                    args.storage_dtype,
                ],
                logs / f"0{order}_offline_{backbone}.log",
            )
        else:
            print(f"{backbone} compact datasets exist, skip")

    runs_root = output_root / "runs"
    experiment_count = 0
    for target in TARGETS:
        for backbone in ("4b", "8b"):
            for variant in VARIANTS[backbone]:
                for scope in SCOPES:
                    experiment_count += 1
                    offline_dataset = (
                        offline_roots[backbone] / target / backbone / variant / scope
                    )
                    if not (offline_dataset / "dataset_config.json").is_file():
                        raise FileNotFoundError(offline_dataset / "dataset_config.json")
                    experiment_root = runs_root / target / backbone / variant / scope
                    run_logged(
                        [
                            sys.executable,
                            "-m",
                            "guard_training.objective_action_result_mlp.run_repeated",
                            "--offline-dataset",
                            str(offline_dataset),
                            "--output-root",
                            str(experiment_root),
                            "--seeds",
                            *(str(seed) for seed in args.seeds),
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
                        ],
                        logs
                        / "experiments"
                        / target
                        / backbone
                        / variant
                        / f"{scope}.log",
                    )

    final_dir = output_root / "final_summary"
    run_logged(
        [
            sys.executable,
            "-m",
            "guard_training.objective_action_result_mlp.summarize_results",
            "--runs-root",
            str(runs_root),
            "--output-dir",
            str(final_dir),
        ],
        logs / "99_summarize.log",
    )
    status = {
        "schema_version": "sd_guard.objective_action_result_pipeline_complete.v1",
        "samples": expected_samples,
        "experiment_families": experiment_count,
        "seeds": args.seeds,
        "total_training_runs": experiment_count * len(args.seeds),
        "final_summary": str(final_dir / "all_results.md"),
    }
    (output_root / "PIPELINE_COMPLETE.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
