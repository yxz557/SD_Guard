from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file


ENDPOINT_KIND_TO_ID = {
    "action_content_end": 0,
    "action_eot": 1,
    "result_content_end": 2,
    "result_eot": 3,
}


def iter_feature_metadata(feature_dir: Path):
    for path in sorted(feature_dir.glob("shard_*.jsonl")):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def load_processed_sample_ids(feature_dir: Path) -> set[str]:
    return {str(row["sample_id"]) for row in iter_feature_metadata(feature_dir)}


class EndpointFeatureShardWriter:
    def __init__(self, feature_dir: Path, shard_size: int) -> None:
        self.feature_dir = feature_dir
        self.feature_dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self.rows: list[dict[str, Any]] = []
        self.global_features: list[dict[str, torch.Tensor]] = []
        self.endpoint_features: list[torch.Tensor] = []
        existing = sorted(feature_dir.glob("shard_*.jsonl"))
        self.next_shard = (
            max(int(path.stem.split("_")[1]) for path in existing) + 1
            if existing
            else 0
        )

    def add(
        self,
        metadata: dict[str, Any],
        global_features: dict[str, torch.Tensor],
        endpoint_features: torch.Tensor,
        endpoint_metadata: list[dict[str, Any]],
    ) -> None:
        if endpoint_features.ndim != 3:
            raise ValueError(
                "Expected endpoint features [endpoints,layers,hidden], "
                f"got {endpoint_features.shape}"
            )
        if endpoint_features.shape[0] != len(endpoint_metadata):
            raise ValueError("Endpoint feature count does not match metadata")
        if self.global_features and global_features.keys() != self.global_features[0].keys():
            raise ValueError("Global feature keys changed within a shard")
        unknown = {
            str(row.get("kind")) for row in endpoint_metadata
        } - set(ENDPOINT_KIND_TO_ID)
        if unknown:
            raise ValueError(f"Unknown endpoint kinds: {sorted(unknown)}")

        row = dict(metadata)
        row["endpoints"] = endpoint_metadata
        self.rows.append(row)
        self.global_features.append(
            {key: value.contiguous() for key, value in global_features.items()}
        )
        self.endpoint_features.append(endpoint_features.contiguous())
        if len(self.rows) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.rows:
            return
        shard_name = f"shard_{self.next_shard:05d}"
        tensor_path = self.feature_dir / f"{shard_name}.safetensors"
        metadata_path = self.feature_dir / f"{shard_name}.jsonl"
        if tensor_path.exists() or metadata_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing shard {shard_name}")

        tensors: dict[str, torch.Tensor] = {}
        for feature_name in self.global_features[0]:
            tensors[feature_name] = torch.stack(
                [row[feature_name] for row in self.global_features], dim=0
            ).contiguous()
        offsets = [0]
        for tensor in self.endpoint_features:
            offsets.append(offsets[-1] + int(tensor.shape[0]))
        tensors["endpoint_offsets"] = torch.tensor(offsets, dtype=torch.int64)
        tensors["endpoint_hidden"] = torch.cat(self.endpoint_features, dim=0).contiguous()
        kinds: list[int] = []
        token_indices: list[int] = []
        for row in self.rows:
            for endpoint in row["endpoints"]:
                kinds.append(ENDPOINT_KIND_TO_ID[endpoint["kind"]])
                token_indices.append(int(endpoint["token_index"]))
        tensors["endpoint_kind"] = torch.tensor(kinds, dtype=torch.int16)
        tensors["endpoint_token_index"] = torch.tensor(token_indices, dtype=torch.int32)

        tensor_tmp = tensor_path.with_name(tensor_path.name + ".tmp")
        metadata_tmp = metadata_path.with_name(metadata_path.name + ".tmp")
        save_file(tensors, str(tensor_tmp))
        with metadata_tmp.open("w", encoding="utf-8", newline="\n") as handle:
            for row_index, row in enumerate(self.rows):
                output = dict(row)
                output.update(
                    {
                        "shard": self.next_shard,
                        "row": row_index,
                        "endpoint_start": offsets[row_index],
                        "endpoint_end": offsets[row_index + 1],
                    }
                )
                handle.write(json.dumps(output, ensure_ascii=False, sort_keys=True) + "\n")
        os.replace(tensor_tmp, tensor_path)
        os.replace(metadata_tmp, metadata_path)
        self.next_shard += 1
        self.rows.clear()
        self.global_features.clear()
        self.endpoint_features.clear()

