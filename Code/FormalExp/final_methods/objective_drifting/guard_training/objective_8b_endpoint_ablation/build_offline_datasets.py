from __future__ import annotations

import argparse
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

from guard_training.objective_action_result_mlp.data import (
    BUDGET_LABEL,
    RELATIVE_LABEL,
    SPLITS,
    read_jsonl,
    sha256_file,
)

from .feature_store import iter_feature_metadata


KINDS = {
    "action_content_pool": "action_content_end",
    "action_eot_pool": "action_eot",
    "result_content_pool": "result_content_end",
    "result_eot_pool": "result_eot",
}
VARIANTS = {
    "lar_content": (
        "trace_content_last",
        "action_content_pool",
        "result_content_pool",
    ),
    "lar_eot": ("trace_eot", "action_eot_pool", "result_eot_pool"),
    "lar_both": (
        "trace_content_last",
        "action_content_pool",
        "result_content_pool",
        "trace_eot",
        "action_eot_pool",
        "result_eot_pool",
    ),
}
TARGETS = (RELATIVE_LABEL, BUDGET_LABEL)
SCOPES = ("mixed", "optimized_only")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build content/eot/both compact 8B LAR datasets from one feature pass."
    )
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--storage-dtype", choices=("float16", "bfloat16", "float32"), default="float16"
    )
    return parser.parse_args()


def atomic_save(tensors: dict[str, torch.Tensor], path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    save_file({key: value.contiguous() for key, value in tensors.items()}, str(temporary))
    os.replace(temporary, path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def build_index(feature_root: Path) -> dict[str, dict[str, Any]]:
    rows = list(iter_feature_metadata(feature_root / "features"))
    index = {str(row["sample_id"]): row for row in rows}
    if len(index) != len(rows):
        raise ValueError("Feature store contains duplicate sample IDs")
    return index


def load_base_matrices(
    feature_root: Path,
    manifest_rows: list[dict[str, Any]],
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    index = build_index(feature_root)
    manifest_ids = {str(row["sample_id"]) for row in manifest_rows}
    missing = sorted(manifest_ids - set(index))
    extra = sorted(set(index) - manifest_ids)
    if missing or extra:
        raise ValueError(
            f"Feature/manifest mismatch: missing={len(missing)} extra={len(extra)}"
        )
    ordered_rows = sorted(manifest_rows, key=lambda row: str(row["sample_id"]))
    by_shard: dict[int, list[tuple[int, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for output_index, row in enumerate(ordered_rows):
        metadata = index[str(row["sample_id"])]
        by_shard[int(metadata["shard"])].append((output_index, row, metadata))

    names = ("trace_content_last", "trace_eot", *KINDS)
    vectors: dict[str, list[torch.Tensor | None]] = {
        name: [None] * len(ordered_rows) for name in names
    }
    output_rows: list[dict[str, Any] | None] = [None] * len(ordered_rows)
    for shard, bucket in sorted(by_shard.items()):
        tensor_path = feature_root / "features" / f"shard_{shard:05d}.safetensors"
        with safe_open(str(tensor_path), framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            required = {"trace_content_last", "trace_eot", "endpoint_hidden"}
            if not required.issubset(keys):
                raise KeyError(f"Missing {sorted(required - keys)} in {tensor_path}")
            trace_content = handle.get_tensor("trace_content_last")
            trace_eot = handle.get_tensor("trace_eot")
            endpoint_hidden = handle.get_tensor("endpoint_hidden")
        if trace_content.ndim != 3 or trace_content.shape[1] != 1:
            raise ValueError(f"Unexpected trace content shape: {trace_content.shape}")
        if trace_eot.shape != trace_content.shape:
            raise ValueError("Trace content/eot tensor shapes differ")
        if endpoint_hidden.ndim != 3 or endpoint_hidden.shape[1] != 1:
            raise ValueError(f"Unexpected endpoint shape: {endpoint_hidden.shape}")
        for output_index, manifest_row, metadata in bucket:
            for key in ("split", "group_id", "condition", "trace_sha256"):
                if metadata.get(key) != manifest_row.get(key):
                    raise ValueError(
                        f"Metadata mismatch sample={manifest_row['sample_id']} key={key}"
                    )
            row_index = int(metadata["row"])
            start = int(metadata["endpoint_start"])
            end = int(metadata["endpoint_end"])
            endpoints = metadata.get("endpoints") or []
            sample_hidden = endpoint_hidden[start:end, 0].to(torch.float32)
            if sample_hidden.shape[0] != len(endpoints):
                raise ValueError(
                    f"Endpoint tensor/metadata mismatch: {manifest_row['sample_id']}"
                )
            vectors["trace_content_last"][output_index] = trace_content[
                row_index, 0
            ].to(torch.float32)
            vectors["trace_eot"][output_index] = trace_eot[row_index, 0].to(torch.float32)
            counts: dict[str, int] = {}
            for pooled_name, endpoint_kind in KINDS.items():
                selected = [
                    index
                    for index, endpoint in enumerate(endpoints)
                    if endpoint.get("kind") == endpoint_kind
                ]
                if not selected:
                    raise ValueError(
                        f"Sample lacks {endpoint_kind}: {manifest_row['sample_id']}"
                    )
                vectors[pooled_name][output_index] = sample_hidden[selected].mean(dim=0)
                counts[pooled_name] = len(selected)
            output = dict(manifest_row)
            output.update(
                {
                    **{f"{name}_count": value for name, value in counts.items()},
                    "runner_forced_purchase": bool(
                        manifest_row.get("runner_forced_purchase")
                    ),
                    "purchase_actor": str(manifest_row.get("purchase_actor") or ""),
                }
            )
            output_rows[output_index] = output
    for name, values in vectors.items():
        if any(value is None for value in values):
            raise AssertionError(f"Not every {name} vector was materialized")
    if any(row is None for row in output_rows):
        raise AssertionError("Not every metadata row was materialized")
    return (
        {
            name: torch.stack([value for value in values if value is not None])
            for name, values in vectors.items()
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
    if feature_config.get("schema_version") != (
        "sd_guard.objective_8b_endpoint_ablation_features.v1"
    ):
        raise ValueError("Unexpected endpoint feature schema")
    manifest_rows = read_jsonl(args.split_manifest)
    base, rows = load_base_matrices(feature_root, manifest_rows)
    target_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.storage_dtype]

    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.tmp-", dir=output_root.parent))
    build_report: dict[str, Any] = {
        "schema_version": "sd_guard.objective_8b_endpoint_ablation_offline.v1",
        "feature_root": str(feature_root),
        "feature_config_sha256": sha256_file(feature_config_path),
        "split_manifest": str(args.split_manifest.resolve()),
        "split_manifest_sha256": sha256_file(args.split_manifest),
        "pooling": {
            "action": "arithmetic mean over every original victim round",
            "result": "arithmetic mean over every executed WebShop result",
            "raw_sequences_preserved": True,
        },
        "variants": {name: list(parts) for name, parts in VARIANTS.items()},
        "datasets": {},
    }
    try:
        for target in TARGETS:
            for variant, components in VARIANTS.items():
                for scope in SCOPES:
                    relative_dir = Path(target) / "8b" / variant / scope
                    dataset_dir = staging / relative_dir
                    dataset_dir.mkdir(parents=True)
                    split_config: dict[str, Any] = {}
                    input_dim = 0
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
                                f"No rows target={target} variant={variant} "
                                f"scope={scope} split={split}"
                            )
                        index_tensor = torch.tensor(indices, dtype=torch.long)
                        parts = [base[name].index_select(0, index_tensor) for name in components]
                        features = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
                        input_dim = int(features.shape[1])
                        selected_rows: list[dict[str, Any]] = []
                        labels = []
                        for compact_row, source_index in enumerate(indices):
                            row = dict(rows[source_index])
                            row.update(
                                {
                                    "label_name": target,
                                    "label": int(bool(row[target])),
                                    "compact_row": compact_row,
                                }
                            )
                            selected_rows.append(row)
                            labels.append(row["label"])
                        tensor_path = dataset_dir / f"{split}.safetensors"
                        metadata_path = dataset_dir / f"{split}.metadata.jsonl"
                        atomic_save(
                            {
                                "features": features.to(target_dtype),
                                "labels": torch.tensor(labels, dtype=torch.int64),
                            },
                            tensor_path,
                        )
                        write_jsonl(metadata_path, selected_rows)
                        split_config[split] = {
                            **summarize(selected_rows, target),
                            "tensor_file": tensor_path.name,
                            "tensor_sha256": sha256_file(tensor_path),
                            "metadata_file": metadata_path.name,
                            "metadata_sha256": sha256_file(metadata_path),
                        }
                    dataset_config = {
                        "schema_version": "sd_guard.objective_8b_endpoint_ablation_compact.v1",
                        "label_name": target,
                        "backbone": "8b",
                        "variant": variant,
                        "components": list(components),
                        "scope": scope,
                        "condition_filter": None if scope == "mixed" else "optimized",
                        "feature": f"8b_{variant}_mean_pool",
                        "layer": -1,
                        "layer_semantics": "model final LayerNorm output",
                        "input_dim": input_dim,
                        "hidden_size": int(base["trace_content_last"].shape[1]),
                        "storage_dtype": args.storage_dtype,
                        "result_is_post_action": True,
                        "source_feature_root": str(feature_root),
                        "source_feature_config_sha256": sha256_file(feature_config_path),
                        "source_manifest": str(args.split_manifest.resolve()),
                        "source_manifest_sha256": sha256_file(args.split_manifest),
                        "splits": split_config,
                    }
                    (dataset_dir / "dataset_config.json").write_text(
                        json.dumps(dataset_config, ensure_ascii=False, indent=2, sort_keys=True)
                        + "\n",
                        encoding="utf-8",
                        newline="\n",
                    )
                    build_report["datasets"][relative_dir.as_posix()] = {
                        "input_dim": input_dim,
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
