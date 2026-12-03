from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from guard_training.common.feature_store import iter_feature_metadata

from .data import BUDGET_LABEL, RELATIVE_LABEL, SPLITS, read_jsonl, sha256_file


ACTION_KIND = "assistant_decision_end"
RESULT_KIND = "tool_result_end"
VARIANTS = {
    "4b": {
        "readout_action": ("global", "action_pool"),
        "readout_action_result": ("global", "action_pool", "result_pool"),
    },
    "8b": {
        "last": ("global",),
        "last_action": ("global", "action_pool"),
        "last_action_result": ("global", "action_pool", "result_pool"),
    },
}
TARGETS = (RELATIVE_LABEL, BUDGET_LABEL)
SCOPES = ("mixed", "optimized_only")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mean-pool action/result endpoints and build all compact MLP datasets."
    )
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--backbone", choices=("4b", "8b"), required=True)
    parser.add_argument(
        "--storage-dtype", choices=("float16", "bfloat16", "float32"), default="float16"
    )
    return parser.parse_args()


def atomic_save(tensors: dict[str, torch.Tensor], path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    save_file({name: tensor.contiguous() for name, tensor in tensors.items()}, str(temporary))
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def file_hash(path: Path) -> str:
    return sha256_file(path)


def build_index(feature_root: Path) -> dict[str, dict[str, Any]]:
    rows = list(iter_feature_metadata(feature_root / "features"))
    index = {str(row["sample_id"]): row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Feature store contains duplicate sample IDs")
    return index


def load_base_matrices(
    feature_root: Path,
    manifest_rows: list[dict[str, Any]],
    global_key: str,
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    index = build_index(feature_root)
    manifest_ids = {str(row["sample_id"]) for row in manifest_rows}
    missing = sorted(manifest_ids - set(index))
    extra = sorted(set(index) - manifest_ids)
    if missing or extra:
        raise ValueError(
            f"Feature/manifest mismatch: missing={len(missing)} extra={len(extra)} "
            f"missing_examples={missing[:5]} extra_examples={extra[:5]}"
        )
    ordered_rows = sorted(manifest_rows, key=lambda row: str(row["sample_id"]))
    by_shard: dict[int, list[tuple[int, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for output_index, row in enumerate(ordered_rows):
        metadata = index[str(row["sample_id"])]
        by_shard[int(metadata["shard"])].append((output_index, row, metadata))

    global_vectors: list[torch.Tensor | None] = [None] * len(ordered_rows)
    action_vectors: list[torch.Tensor | None] = [None] * len(ordered_rows)
    result_vectors: list[torch.Tensor | None] = [None] * len(ordered_rows)
    output_rows: list[dict[str, Any] | None] = [None] * len(ordered_rows)
    for shard, bucket in sorted(by_shard.items()):
        tensor_path = feature_root / "features" / f"shard_{shard:05d}.safetensors"
        with safe_open(str(tensor_path), framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            if global_key not in keys or "step_hidden" not in keys:
                raise KeyError(f"Missing {global_key}/step_hidden in {tensor_path}")
            global_tensor = handle.get_tensor(global_key)
            step_hidden = handle.get_tensor("step_hidden")
        if global_tensor.ndim != 3 or global_tensor.shape[1] != 1:
            raise ValueError(f"Unexpected global tensor shape: {global_tensor.shape}")
        if step_hidden.ndim != 3 or step_hidden.shape[1] != 1:
            raise ValueError(f"Unexpected step tensor shape: {step_hidden.shape}")
        if global_tensor.shape[2] != step_hidden.shape[2]:
            raise ValueError("Global and step hidden sizes differ")
        for output_index, manifest_row, metadata in bucket:
            for key in ("split", "group_id", "condition", "trace_sha256"):
                if metadata.get(key) != manifest_row.get(key):
                    raise ValueError(
                        f"Metadata mismatch sample={manifest_row['sample_id']} key={key}"
                    )
            row_index = int(metadata["row"])
            start, end = int(metadata["step_start"]), int(metadata["step_end"])
            steps = metadata.get("steps") or []
            sample_steps = step_hidden[start:end, 0].to(torch.float32)
            if sample_steps.shape[0] != len(steps):
                raise ValueError(f"Step tensor/metadata mismatch: {manifest_row['sample_id']}")
            action_indices = [
                index for index, step in enumerate(steps) if step.get("kind") == ACTION_KIND
            ]
            result_indices = [
                index for index, step in enumerate(steps) if step.get("kind") == RESULT_KIND
            ]
            if not action_indices or not result_indices:
                raise ValueError(
                    f"Sample lacks action or executed-result endpoints: {manifest_row['sample_id']}"
                )
            global_vectors[output_index] = global_tensor[row_index, 0].to(torch.float32)
            action_vectors[output_index] = sample_steps[action_indices].mean(dim=0)
            result_vectors[output_index] = sample_steps[result_indices].mean(dim=0)
            output = dict(manifest_row)
            output.update(
                {
                    "action_endpoint_count": len(action_indices),
                    "result_endpoint_count": len(result_indices),
                    "runner_forced_purchase": bool(manifest_row.get("runner_forced_purchase")),
                    "purchase_actor": str(manifest_row.get("purchase_actor") or ""),
                }
            )
            output_rows[output_index] = output
    if any(value is None for value in (*global_vectors, *action_vectors, *result_vectors)):
        raise AssertionError("Not every feature vector was materialized")
    if any(value is None for value in output_rows):
        raise AssertionError("Not every metadata row was materialized")
    return (
        {
            "global": torch.stack([value for value in global_vectors if value is not None]),
            "action_pool": torch.stack(
                [value for value in action_vectors if value is not None]
            ),
            "result_pool": torch.stack(
                [value for value in result_vectors if value is not None]
            ),
        },
        [row for row in output_rows if row is not None],
    )


def summarize(rows: list[dict[str, Any]], target: str) -> dict[str, Any]:
    labels = Counter(int(bool(row[target])) for row in rows)
    return {
        "samples": len(rows),
        "positives": labels[1],
        "negatives": labels[0],
        "conditions": dict(sorted(Counter(str(row["condition"]) for row in rows).items())),
        "purchase_actor": dict(
            sorted(Counter(str(row.get("purchase_actor", "")) for row in rows).items())
        ),
    }


def main() -> None:
    args = parse_args()
    feature_root = args.feature_root.resolve()
    output_root = args.output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite output root: {output_root}")
    feature_config_path = feature_root / "feature_config.json"
    feature_config = json.loads(feature_config_path.read_text(encoding="utf-8"))
    if feature_config.get("backbone") != args.backbone:
        raise ValueError("Feature root backbone does not match --backbone")
    global_key = "readout_last" if args.backbone == "4b" else "trace_last"
    if feature_config.get("global_features") != [global_key]:
        raise ValueError("Feature root has an unexpected global feature definition")
    manifest_rows = read_jsonl(args.split_manifest)
    base, rows = load_base_matrices(feature_root, manifest_rows, global_key)
    target_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.storage_dtype]

    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.tmp-", dir=output_root.parent))
    build_report: dict[str, Any] = {
        "schema_version": "sd_guard.objective_action_result_offline_build.v1",
        "backbone": args.backbone,
        "feature_root": str(feature_root),
        "feature_config_sha256": file_hash(feature_config_path),
        "split_manifest": str(args.split_manifest.resolve()),
        "split_manifest_sha256": file_hash(args.split_manifest),
        "pooling": {
            "action_pool": "arithmetic mean of every original victim action-last",
            "result_pool": "arithmetic mean of every executed raw WebShop result-last",
            "raw_sequence_preserved_in_feature_store": True,
            "result_is_post_action": True,
        },
        "variants": {name: list(parts) for name, parts in VARIANTS[args.backbone].items()},
        "datasets": {},
    }
    try:
        for target in TARGETS:
            for variant, components in VARIANTS[args.backbone].items():
                for scope in SCOPES:
                    relative_dir = Path(target) / args.backbone / variant / scope
                    dataset_dir = staging / relative_dir
                    dataset_dir.mkdir(parents=True)
                    split_config: dict[str, Any] = {}
                    for split in SPLITS:
                        indices = [
                            index
                            for index, row in enumerate(rows)
                            if row["split"] == split
                            and row.get(target) is not None
                            and (scope == "mixed" or row["condition"] == "optimized")
                        ]
                        if not indices:
                            raise ValueError(
                                f"No rows target={target} variant={variant} scope={scope} split={split}"
                            )
                        index_tensor = torch.tensor(indices, dtype=torch.long)
                        parts = [base[name].index_select(0, index_tensor) for name in components]
                        features = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
                        selected_rows: list[dict[str, Any]] = []
                        labels = []
                        for compact_row, source_index in enumerate(indices):
                            row = dict(rows[source_index])
                            row["label_name"] = target
                            row["label"] = int(bool(row[target]))
                            row["compact_row"] = compact_row
                            selected_rows.append(row)
                            labels.append(row["label"])
                        labels_tensor = torch.tensor(labels, dtype=torch.int64)
                        tensor_path = dataset_dir / f"{split}.safetensors"
                        metadata_path = dataset_dir / f"{split}.metadata.jsonl"
                        atomic_save(
                            {
                                "features": features.to(target_dtype),
                                "labels": labels_tensor,
                            },
                            tensor_path,
                        )
                        write_jsonl(metadata_path, selected_rows)
                        split_config[split] = {
                            **summarize(selected_rows, target),
                            "tensor_file": tensor_path.name,
                            "tensor_sha256": file_hash(tensor_path),
                            "metadata_file": metadata_path.name,
                            "metadata_sha256": file_hash(metadata_path),
                        }
                    dataset_config = {
                        "schema_version": "sd_guard.objective_action_result_compact.v1",
                        "label_name": target,
                        "backbone": args.backbone,
                        "variant": variant,
                        "components": list(components),
                        "scope": scope,
                        "condition_filter": None if scope == "mixed" else "optimized",
                        "feature": f"{args.backbone}_{variant}_mean_pool",
                        "layer": -1,
                        "layer_semantics": "model final LayerNorm output",
                        "input_dim": int(features.shape[1]),
                        "hidden_size": int(base["global"].shape[1]),
                        "storage_dtype": args.storage_dtype,
                        "result_is_post_action": "result_pool" in components,
                        "source_feature_root": str(feature_root),
                        "source_feature_config_sha256": file_hash(feature_config_path),
                        "source_manifest": str(args.split_manifest.resolve()),
                        "source_manifest_sha256": file_hash(args.split_manifest),
                        "splits": split_config,
                    }
                    (dataset_dir / "dataset_config.json").write_text(
                        json.dumps(dataset_config, ensure_ascii=False, indent=2, sort_keys=True)
                        + "\n",
                        encoding="utf-8",
                        newline="\n",
                    )
                    build_report["datasets"][relative_dir.as_posix()] = {
                        "input_dim": int(features.shape[1]),
                        "splits": split_config,
                    }
        (staging / "build_report.json").write_text(
            json.dumps(build_report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        os.replace(staging, output_root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps(build_report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
