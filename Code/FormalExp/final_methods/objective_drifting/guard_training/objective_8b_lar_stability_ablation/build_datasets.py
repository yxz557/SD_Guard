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
from guard_training.objective_8b_endpoint_ablation.feature_store import (
    iter_feature_metadata,
)


TARGETS = (RELATIVE_LABEL, BUDGET_LABEL)
SCOPES = ("mixed", "optimized_only")
STRUCTURAL_VARIANTS = {
    "lar_mean": ("trace", "action_mean", "result_mean"),
    "lar_final_result": ("trace", "action_mean", "result_final"),
    "lar_final_action_result": ("trace", "action_final", "result_final"),
}
SKETCH_DIMS = (4096, 2048, 512)
ALL_VARIANTS = (
    *STRUCTURAL_VARIANTS,
    *(f"lar_sketch_{dimension}" for dimension in SKETCH_DIMS),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build full, CountSketch-reduced, and final-result 8B LAR content "
            "datasets without another model forward."
        )
    )
    parser.add_argument("--feature-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--storage-dtype", choices=("float16", "bfloat16", "float32"), default="float16"
    )
    parser.add_argument("--sketch-seed", type=int, default=20261125)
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
    if len(rows) != len(index):
        raise ValueError("Duplicate sample IDs in feature store")
    return index


def _endpoint_indices(endpoints: list[dict[str, Any]], kind: str) -> list[int]:
    selected = [index for index, endpoint in enumerate(endpoints) if endpoint.get("kind") == kind]
    return sorted(selected, key=lambda index: int(endpoints[index].get("round_index", -1)))


def load_components(
    feature_root: Path,
    manifest_rows: list[dict[str, Any]],
) -> tuple[dict[str, torch.Tensor], list[dict[str, Any]]]:
    index = build_index(feature_root)
    manifest_ids = {str(row["sample_id"]) for row in manifest_rows}
    missing = sorted(manifest_ids - set(index))
    extra = sorted(set(index) - manifest_ids)
    if missing or extra:
        raise ValueError(f"Feature/manifest mismatch: missing={len(missing)} extra={len(extra)}")

    ordered_rows = sorted(manifest_rows, key=lambda row: str(row["sample_id"]))
    by_shard: dict[int, list[tuple[int, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for output_index, row in enumerate(ordered_rows):
        metadata = index[str(row["sample_id"])]
        by_shard[int(metadata["shard"])].append((output_index, row, metadata))

    names = ("trace", "action_mean", "action_final", "result_mean", "result_final")
    vectors: dict[str, list[torch.Tensor | None]] = {
        name: [None] * len(ordered_rows) for name in names
    }
    output_rows: list[dict[str, Any] | None] = [None] * len(ordered_rows)
    for shard, bucket in sorted(by_shard.items()):
        tensor_path = feature_root / "features" / f"shard_{shard:05d}.safetensors"
        with safe_open(str(tensor_path), framework="pt", device="cpu") as handle:
            required = {"trace_content_last", "endpoint_hidden"}
            if not required.issubset(set(handle.keys())):
                raise KeyError(f"Missing {sorted(required - set(handle.keys()))} in {tensor_path}")
            trace_content = handle.get_tensor("trace_content_last")
            endpoint_hidden = handle.get_tensor("endpoint_hidden")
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
                raise ValueError(f"Endpoint mismatch for {manifest_row['sample_id']}")
            action = _endpoint_indices(endpoints, "action_content_end")
            result = _endpoint_indices(endpoints, "result_content_end")
            if not action or not result:
                raise ValueError(f"Missing content endpoints for {manifest_row['sample_id']}")
            vectors["trace"][output_index] = trace_content[row_index, 0].to(torch.float32)
            vectors["action_mean"][output_index] = sample_hidden[action].mean(dim=0)
            vectors["action_final"][output_index] = sample_hidden[action[-1]]
            vectors["result_mean"][output_index] = sample_hidden[result].mean(dim=0)
            vectors["result_final"][output_index] = sample_hidden[result[-1]]
            output = dict(manifest_row)
            output.update(
                {
                    "action_endpoint_count": len(action),
                    "result_endpoint_count": len(result),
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


def _split_dimensions(total: int, parts: int) -> list[int]:
    base, remainder = divmod(total, parts)
    return [base + int(index < remainder) for index in range(parts)]


def countsketch_block(features: torch.Tensor, output_dim: int, seed: int) -> torch.Tensor:
    if features.ndim != 2 or output_dim <= 0:
        raise ValueError("CountSketch expects [samples,features] and a positive output dim")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    buckets = torch.randint(
        0, output_dim, (features.shape[1],), generator=generator, dtype=torch.int64
    )
    signs = torch.randint(
        0, 2, (features.shape[1],), generator=generator, dtype=torch.int8
    ).to(torch.float32)
    signs.mul_(2).sub_(1)
    output = torch.zeros((features.shape[0], output_dim), dtype=torch.float32)
    output.index_add_(1, buckets, features.to(torch.float32) * signs.unsqueeze(0))
    return output


def branch_countsketch(
    features: torch.Tensor,
    output_dim: int,
    seed: int,
    branches: int = 3,
) -> torch.Tensor:
    if features.shape[1] % branches:
        raise ValueError("Input dimension must divide evenly into semantic branches")
    input_parts = features.chunk(branches, dim=1)
    output_parts = _split_dimensions(output_dim, branches)
    return torch.cat(
        [
            countsketch_block(part, part_dim, seed + 1009 * index)
            for index, (part, part_dim) in enumerate(zip(input_parts, output_parts, strict=True))
        ],
        dim=1,
    )


def summarize(rows: list[dict[str, Any]], target: str) -> dict[str, Any]:
    labels = Counter(int(bool(row[target])) for row in rows)
    return {
        "samples": len(rows),
        "positives": labels[1],
        "negatives": labels[0],
        "conditions": dict(sorted(Counter(str(row["condition"]) for row in rows).items())),
    }


def materialize_variant(
    staging: Path,
    variant: str,
    features_all: torch.Tensor,
    rows: list[dict[str, Any]],
    target_dtype: torch.dtype,
    source: dict[str, Any],
) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for target in TARGETS:
        for scope in SCOPES:
            dataset_dir = staging / target / "8b" / variant / scope
            dataset_dir.mkdir(parents=True)
            split_config: dict[str, Any] = {}
            for split in SPLITS:
                indices = [
                    index
                    for index, row in enumerate(rows)
                    if row["split"] == split
                    and row[target] is not None
                    and (scope == "mixed" or row["condition"] == "optimized")
                ]
                if not indices:
                    raise ValueError(f"No rows for target={target} variant={variant} split={split}")
                index_tensor = torch.tensor(indices, dtype=torch.long)
                selected_features = features_all.index_select(0, index_tensor)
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
                        "features": selected_features.to(target_dtype),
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
            config = {
                "schema_version": "sd_guard.objective_8b_endpoint_ablation_compact.v1",
                "label_name": target,
                "backbone": "8b",
                "variant": variant,
                "scope": scope,
                "condition_filter": None if scope == "mixed" else "optimized",
                "feature": f"8b_{variant}",
                "layer": -1,
                "layer_semantics": "model final LayerNorm output",
                "input_dim": int(features_all.shape[1]),
                "storage_dtype": str(target_dtype).removeprefix("torch."),
                "result_is_post_action": True,
                "source": source,
                "splits": split_config,
            }
            (dataset_dir / "dataset_config.json").write_text(
                json.dumps(config, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
                newline="\n",
            )
            report[f"{target}/8b/{variant}/{scope}"] = {
                "input_dim": int(features_all.shape[1]),
                "splits": split_config,
            }
    return report


def main() -> None:
    args = parse_args()
    output_root = args.output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite output root: {output_root}")
    feature_root = args.feature_root.resolve()
    feature_config_path = feature_root / "feature_config.json"
    feature_config = json.loads(feature_config_path.read_text(encoding="utf-8"))
    if feature_config.get("schema_version") != "sd_guard.objective_8b_endpoint_ablation_features.v1":
        raise ValueError("Unexpected endpoint feature schema")
    manifest_rows = read_jsonl(args.split_manifest)
    components, rows = load_components(feature_root, manifest_rows)
    target_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.storage_dtype]
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.tmp-", dir=output_root.parent))
    source = {
        "feature_root": str(feature_root),
        "feature_config_sha256": sha256_file(feature_config_path),
        "split_manifest": str(args.split_manifest.resolve()),
        "split_manifest_sha256": sha256_file(args.split_manifest),
        "sketch_seed": args.sketch_seed,
    }
    build_report: dict[str, Any] = {
        "schema_version": "sd_guard.objective_8b_lar_stability_datasets.v1",
        "source": source,
        "variants": {},
        "datasets": {},
    }
    try:
        lar_mean = torch.cat(
            [components[name] for name in STRUCTURAL_VARIANTS["lar_mean"]], dim=1
        )
        build_report["variants"]["lar_mean"] = {
            "components": list(STRUCTURAL_VARIANTS["lar_mean"]),
            "projection": None,
        }
        build_report["datasets"].update(
            materialize_variant(staging, "lar_mean", lar_mean, rows, target_dtype, source)
        )
        for dimension in SKETCH_DIMS:
            variant = f"lar_sketch_{dimension}"
            projected = branch_countsketch(lar_mean, dimension, args.sketch_seed)
            build_report["variants"][variant] = {
                "components": list(STRUCTURAL_VARIANTS["lar_mean"]),
                "projection": "branch-preserving CountSketch",
                "output_dim": dimension,
            }
            build_report["datasets"].update(
                materialize_variant(staging, variant, projected, rows, target_dtype, source)
            )
            del projected
        del lar_mean

        for variant in ("lar_final_result", "lar_final_action_result"):
            features = torch.cat(
                [components[name] for name in STRUCTURAL_VARIANTS[variant]], dim=1
            )
            build_report["variants"][variant] = {
                "components": list(STRUCTURAL_VARIANTS[variant]),
                "projection": None,
            }
            build_report["datasets"].update(
                materialize_variant(staging, variant, features, rows, target_dtype, source)
            )
            del features
        (staging / "build_report.json").write_text(
            json.dumps(build_report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        os.replace(staging, output_root)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps({"output_root": str(output_root), "variants": list(ALL_VARIANTS)}, indent=2))


if __name__ == "__main__":
    main()

