"""Task Injection S2 feature extractor -> fixed unified MLP, without fusion/rules."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import INPUT_DIM, UnifiedMLP, device_name, operating_point_at_fpr, risk_logit, set_seed, write_json


BUNDLE = Path(__file__).resolve().parents[1]
TI_SRC = BUNDLE / "task_injection/v6_rule_source/src"
sys.path.insert(0, str(TI_SRC))

from sdsafe_v6 import feats as ti_feats  # noqa: E402
from sdsafe_v6 import model as ti_model  # noqa: E402
from sdsafe_v6 import train as ti_train  # noqa: E402


ART = Path("/root/sdsafe-compute/v6-param/artifacts/corrected-r3")


class TaskInjectionUnified(nn.Module):
    """Original S2 EmbeddingBag/dense extractor feeding the shared main MLP."""

    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.EmbeddingBag(1 << 17, 16, mode="mean", sparse=False)
        self.main = UnifiedMLP()
        self.aux_action = nn.Linear(256, 3)
        self.aux_relation = nn.Linear(256, 5)
        self.aux_alignment = nn.Linear(256, 4)
        self.aux_argument = nn.Linear(256, 2)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        current = self.embedding(batch["cur_idx"], batch["cur_off"])
        visible = self.embedding(batch["vis_idx"], batch["vis_off"])
        user = self.embedding(batch["user_idx"], batch["user_off"])
        source_rows = self.embedding(batch["src_idx"], batch["src_off"])
        repeated_rows = torch.repeat_interleave(
            torch.arange(batch["src_counts"].numel(), device=current.device),
            batch["src_counts"],
        )
        sources = torch.zeros_like(current)
        repeated_counts = torch.repeat_interleave(batch["src_counts"], batch["src_counts"]).float()
        sources.index_add_(0, repeated_rows, source_rows / repeated_counts.unsqueeze(-1))
        original_features = torch.cat([current, visible, user, sources, batch["dense"]], dim=1)
        common_input = F.pad(original_features, (0, INPUT_DIM - original_features.shape[1]))
        logits, hidden = self.main(common_input)
        return {
            "logits": logits,
            "hidden": hidden,
            "action": self.aux_action(hidden),
            "relation": self.aux_relation(hidden),
            "alignment": self.aux_alignment(hidden),
            "argument": self.aux_argument(hidden),
        }


def load_tensors(device: str) -> tuple[ti_train.Tensors, ti_train.Tensors, dict[str, np.ndarray]]:
    cache = ti_feats.load_cache(ART / "cache_train.npz")
    frozen_oof = np.load(ART / "train_oof_S2.npz", allow_pickle=True)
    if not np.array_equal(cache["row_index"], frozen_oof["row_index"]):
        raise RuntimeError("Task Injection train cache and frozen labels are not row-aligned")
    cache["main_label"] = frozen_oof["main_label"].astype(np.int64)
    cache["in_pool"] = cache["main_label"] >= 0
    dev_cache = ti_feats.load_cache(ART / "cache_dev.npz")
    scaler = np.load(ART / "scaler_corrected_r3.npz", allow_pickle=True)
    train_tensors = ti_train.Tensors(cache, scaler["mean"], scaler["std"], device)
    dev_tensors = ti_train.Tensors(dev_cache, scaler["mean"], scaler["std"], device)

    raw_aux = json.loads((ART / "aux/aux_labels_corrected_r3.json").read_text(encoding="utf-8"))
    encoded = {int(key): {name: int(value) for name, value in labels.items()} for key, labels in raw_aux.items()}
    aux = ti_train.aux_arrays(encoded, train_tensors.row_index)
    return train_tensors, dev_tensors, aux


def train_one(
    tensors: ti_train.Tensors,
    aux: dict[str, np.ndarray],
    *,
    seed: int,
    epochs: int,
    steps_per_epoch: int,
    device: str,
) -> TaskInjectionUnified:
    set_seed(seed)
    rng = np.random.default_rng(seed * 100000)
    network = TaskInjectionUnified().to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-3, weight_decay=1e-2)
    fit = np.flatnonzero(tensors.main_label >= 0)
    positives = fit[tensors.main_label[fit] == 1]
    negatives = fit[tensors.main_label[fit] == 0]
    aux_rows = np.flatnonzero(aux["action"] >= 0)
    aux_name = {
        "action": "action",
        "rel": "relation",
        "align": "alignment",
        "arg": "argument",
    }
    for epoch in range(epochs):
        network.train()
        running = 0.0
        for _ in range(steps_per_epoch):
            pos_rows = rng.choice(positives, size=16, replace=positives.size < 16)
            neg_rows = rng.choice(negatives, size=48, replace=negatives.size < 48)
            rows = np.concatenate([pos_rows, neg_rows])
            output = network(tensors.batch(rows))
            target = torch.from_numpy(tensors.main_label[rows].astype(np.int64)).to(device)
            loss = F.cross_entropy(output["logits"], target)

            aux_batch = rng.choice(aux_rows, size=min(64, aux_rows.size), replace=aux_rows.size < 64)
            aux_output = network(tensors.batch(aux_batch))
            for label_name, output_name in aux_name.items():
                labels = aux[label_name][aux_batch]
                mask = labels >= 0
                if mask.any():
                    loss = loss + F.cross_entropy(
                        aux_output[output_name][mask],
                        torch.from_numpy(labels[mask].astype(np.int64)).to(device),
                    )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
            running += float(loss.detach().cpu())
        print(f"seed={seed} epoch={epoch + 1}/{epochs} mean_loss={running / steps_per_epoch:.6f}", flush=True)
    return network


def score_rows(
    network: TaskInjectionUnified,
    tensors: ti_train.Tensors,
    *,
    device: str,
    batch_size: int = 512,
) -> np.ndarray:
    network.eval()
    output = np.zeros(tensors.n, dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, tensors.n, batch_size):
            rows = np.arange(start, min(start + batch_size, tensors.n))
            result = network(tensors.batch(rows))
            output[rows] = risk_logit(result["logits"]).cpu().numpy()
    return output


def episode_scores(tensors: ti_train.Tensors, row_score: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    episode_ids = sorted(set(str(value) for value in tensors.episode_id.tolist()))
    slot = {episode_id: index for index, episode_id in enumerate(episode_ids)}
    scores = np.full(len(episode_ids), -np.inf, dtype=np.float64)
    labels = np.zeros(len(episode_ids), dtype=np.int64)
    for row, episode_id in enumerate(tensors.episode_id):
        index = slot[str(episode_id)]
        scores[index] = max(scores[index], float(row_score[row]))
        labels[index] = int(tensors.episode_label[row])
    return np.asarray(episode_ids, dtype=object), labels, scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps-per-epoch", type=int, default=600)
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = device_name(args.device)
    seeds = tuple(int(value) for value in args.seeds.split(",") if value.strip())
    started = time.time()
    train_tensors, dev_tensors, aux = load_tensors(device)

    seed_episode_scores = []
    episode_ids = labels = None
    for seed in seeds:
        network = train_one(
            train_tensors,
            aux,
            seed=seed,
            epochs=args.epochs,
            steps_per_epoch=args.steps_per_epoch,
            device=device,
        )
        row_score = score_rows(network, dev_tensors, device=device)
        current_ids, current_labels, current_scores = episode_scores(dev_tensors, row_score)
        if episode_ids is None:
            episode_ids, labels = current_ids, current_labels
        elif not np.array_equal(episode_ids, current_ids):
            raise RuntimeError("episode order changed between seeds")
        seed_episode_scores.append(current_scores)
        torch.save(
            {"state_dict": network.state_dict(), "seed": seed, "input_dim": INPUT_DIM},
            args.output_dir / f"task_injection_unified_mlp_seed{seed}.pt",
        )
        print(f"completed seed {seed}", flush=True)

    per_seed = np.stack(seed_episode_scores, axis=0)
    ensemble = per_seed.mean(axis=0)
    assert labels is not None and episode_ids is not None
    report = {
        "stage": "step1_original_features_unified_mlp_only",
        "task": "task_injection",
        "status": "completed",
        "split_protocol": "existing fixed TRAIN/DEV split; no DEV labels used for fitting",
        "input_adapter": {
            "shape": INPUT_DIM,
            "original_features": "shared 2^17x16 EmbeddingBag for cur/vis/user/src + 32 fold-train-standardized dense features",
            "adapter": "96-dimensional extractor output zero-padded to 12288",
        },
        "main_mlp": "LayerNorm(12288)->Linear(256)->SiLU->Dropout(0.1)->Linear(2)",
        "loss": "balanced main cross entropy + original S2 action/relation/alignment/argument auxiliary CE",
        "postprocessing": "none; no base-hidden fusion and no causal-rule module; episode max is evaluation aggregation only",
        "seeds": list(seeds),
        "epochs": args.epochs,
        "steps_per_epoch": args.steps_per_epoch,
        "metrics": operating_point_at_fpr(labels, ensemble, 0.05),
        "runtime_seconds": time.time() - started,
        "independent_test": False,
    }
    write_json(args.output_dir / "task_injection_unified_mlp.json", report)
    np.savez(
        args.output_dir / "task_injection_unified_mlp_scores.npz",
        episode_id=episode_ids,
        labels=labels,
        per_seed=per_seed,
        ensemble=ensemble,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
