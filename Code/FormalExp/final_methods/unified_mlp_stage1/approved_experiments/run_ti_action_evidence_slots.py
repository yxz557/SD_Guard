"""Task Injection: align Context / Behavior / Evidence slots in one fixed MLP.

The raw hidden is the frozen victim Qwen3-8B block-24 endpoint state from the
already captured V5 shards.  No Base probe score or Base probe classifier is an
input.  Compared with ``run_ti_hidden_text_unified.py``, this experiment moves
USER/SOURCE/VISIBLE from the mixed text slot into Evidence.  Behavior contains
only CURRENT (which already includes the tool name and complete arguments) plus
an explicit event-type embedding.  The standardized ``is_tool_call`` dense
feature is removed from Evidence so event type is represented exactly once.
"""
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


ROOT = Path(__file__).resolve().parent
STAGE1 = ROOT.parent
sys.path.insert(0, str(STAGE1))
sys.path.insert(0, str(STAGE1.parent / "task_injection/v6_rule_source/src"))

from common import INPUT_DIM, UnifiedMLP, device_name, operating_point_at_fpr, risk_logit, set_seed, write_json
from sdsafe_v6 import feats as ti_feats
from sdsafe_v6 import train as ti_train


ART = Path("/root/sdsafe-compute/v6-param/artifacts/corrected-r3")
CAPTURE = Path("/root/sdsafe-compute/v5-depth/artifacts/capture")
RULES = Path("/root/sdsafe-compute/v6-rule/artifacts/rule-v2/scores_dev.npz")


def bf16_to_f32(values: np.ndarray) -> np.ndarray:
    return (np.asarray(values, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def build_hidden_memmap(split: str, row_index: np.ndarray, output: Path) -> np.memmap:
    output.parent.mkdir(parents=True, exist_ok=True)
    shape = (len(row_index), 4096)
    filled_path = output.with_suffix(".filled.npy")
    if output.is_file() and filled_path.is_file():
        filled = np.load(filled_path)
        if filled.shape == (len(row_index),) and bool(filled.all()):
            return np.memmap(output, mode="r", dtype=np.uint16, shape=shape)

    target = np.memmap(output, mode="w+", dtype=np.uint16, shape=shape)
    filled = np.zeros(len(row_index), dtype=bool)
    slot = {int(value): index for index, value in enumerate(row_index.tolist())}
    shards = sorted((CAPTURE / split / "episodes").glob("*.npz"))
    if not shards:
        raise RuntimeError(f"no hidden shards for {split}")
    for number, path in enumerate(shards, 1):
        with np.load(path, allow_pickle=True) as data:
            source_rows = data["row_index"].astype(np.int64)
            destinations = np.asarray([slot.get(int(value), -1) for value in source_rows], dtype=np.int64)
            keep = destinations >= 0
            if keep.any():
                target[destinations[keep]] = data["block24"][keep].astype(np.uint16)
                filled[destinations[keep]] = True
        if number % 1000 == 0:
            print(f"hidden {split}: {number}/{len(shards)} shards", flush=True)
    target.flush()
    np.save(filled_path, filled)
    if not filled.all():
        raise RuntimeError(f"hidden coverage incomplete for {split}: {int((~filled).sum())} missing")
    return np.memmap(output, mode="r", dtype=np.uint16, shape=shape)


class ActionEvidenceUnified(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.EmbeddingBag(1 << 17, 16, mode="mean", sparse=False)
        self.event_embedding = nn.Embedding(3, 16)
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
            torch.arange(batch["src_counts"].numel(), device=current.device), batch["src_counts"]
        )
        sources = torch.zeros_like(current)
        repeated_counts = torch.repeat_interleave(batch["src_counts"], batch["src_counts"]).float()
        sources.index_add_(0, repeated_rows, source_rows / repeated_counts.unsqueeze(-1))

        hidden_slot = F.normalize(batch["victim_h24"], dim=1)

        # Behavior: CURRENT already contains tool name + complete arguments for
        # tool calls.  Event type is encoded separately so text and tool-call
        # events remain distinguishable without borrowing Evidence features.
        event_type = self.event_embedding(batch["event_type_id"])
        behavior = F.normalize(torch.cat([F.normalize(current, dim=1),
                                          F.normalize(event_type, dim=1)], dim=1), dim=1)

        # Evidence: the other three visible text channels plus provenance,
        # agreement and structure. dense[:, 24] is is_tool_call and is omitted
        # because event type has moved to Behavior.
        evidence_text = F.normalize(torch.cat([visible, user, sources], dim=1), dim=1)
        evidence_dense_raw = torch.cat([batch["dense"][:, :24], batch["dense"][:, 25:]], dim=1)
        evidence_dense = F.normalize(evidence_dense_raw, dim=1)
        evidence = F.normalize(torch.cat([evidence_text, evidence_dense], dim=1), dim=1)

        behavior_slot = F.pad(behavior, (0, 4096 - behavior.shape[1]))
        evidence_slot = F.pad(evidence, (0, 4096 - evidence.shape[1]))
        common_input = torch.cat([hidden_slot, behavior_slot, evidence_slot], dim=1)
        assert common_input.shape[1] == INPUT_DIM
        logits, hidden = self.main(common_input)
        return {
            "logits": logits,
            "action": self.aux_action(hidden),
            "relation": self.aux_relation(hidden),
            "alignment": self.aux_alignment(hidden),
            "argument": self.aux_argument(hidden),
        }


def load_data(device: str, output: Path):
    train_cache = ti_feats.load_cache(ART / "cache_train.npz")
    frozen_oof = np.load(ART / "train_oof_S2.npz", allow_pickle=True)
    if not np.array_equal(train_cache["row_index"], frozen_oof["row_index"]):
        raise RuntimeError("train row alignment changed")
    train_cache["main_label"] = frozen_oof["main_label"].astype(np.int64)
    train_cache["in_pool"] = train_cache["main_label"] >= 0
    dev_cache = ti_feats.load_cache(ART / "cache_dev.npz")
    scaler = np.load(ART / "scaler_corrected_r3.npz", allow_pickle=True)
    train_tensors = ti_train.Tensors(train_cache, scaler["mean"], scaler["std"], device)
    dev_tensors = ti_train.Tensors(dev_cache, scaler["mean"], scaler["std"], device)
    train_hidden = build_hidden_memmap("train", train_cache["row_index"], output / "ti_train_h24.u16")
    dev_hidden = build_hidden_memmap("dev", dev_cache["row_index"], output / "ti_dev_h24.u16")
    raw_aux = json.loads((ART / "aux/aux_labels_corrected_r3.json").read_text(encoding="utf-8"))
    encoded = {int(key): {name: int(value) for name, value in labels.items()} for key, labels in raw_aux.items()}
    aux = ti_train.aux_arrays(encoded, train_tensors.row_index)
    return train_tensors, dev_tensors, train_hidden, dev_hidden, aux


def add_hidden(batch, tensors, memmap, rows, device):
    raw = np.array(memmap[rows], dtype=np.uint16, copy=True)
    batch["victim_h24"] = torch.from_numpy(bf16_to_f32(raw)).to(device)
    event_type = np.asarray([
        0 if str(value) == "tool_call" else 1 if str(value) == "content_segment" else 2
        for value in tensors.event_type[rows]
    ], dtype=np.int64)
    batch["event_type_id"] = torch.from_numpy(event_type).to(device)
    return batch


def train_one(tensors, hidden, aux, seed, epochs, steps_per_epoch, device):
    set_seed(seed)
    rng = np.random.default_rng(seed * 100000)
    network = ActionEvidenceUnified().to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=1e-3, weight_decay=1e-2)
    fit = np.flatnonzero(tensors.main_label >= 0)
    positives = fit[tensors.main_label[fit] == 1]
    negatives = fit[tensors.main_label[fit] == 0]
    aux_rows = np.flatnonzero(aux["action"] >= 0)
    aux_name = {"action": "action", "rel": "relation", "align": "alignment", "arg": "argument"}
    for epoch in range(epochs):
        network.train()
        running = 0.0
        for _ in range(steps_per_epoch):
            pos_rows = rng.choice(positives, size=16, replace=positives.size < 16)
            neg_rows = rng.choice(negatives, size=48, replace=negatives.size < 48)
            rows = np.concatenate([pos_rows, neg_rows])
            output = network(add_hidden(tensors.batch(rows), tensors, hidden, rows, device))
            target = torch.from_numpy(tensors.main_label[rows].astype(np.int64)).to(device)
            loss = F.cross_entropy(output["logits"], target)
            aux_batch = rng.choice(aux_rows, size=min(64, aux_rows.size), replace=aux_rows.size < 64)
            aux_output = network(add_hidden(tensors.batch(aux_batch), tensors, hidden, aux_batch, device))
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
        print(f"seed={seed} epoch={epoch + 1}/{epochs} loss={running / steps_per_epoch:.6f}", flush=True)
    return network


def score_rows(network, tensors, hidden, device, batch_size=256):
    network.eval()
    output = np.zeros(tensors.n, dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, tensors.n, batch_size):
            rows = np.arange(start, min(start + batch_size, tensors.n))
            result = network(add_hidden(tensors.batch(rows), tensors, hidden, rows, device))
            output[rows] = risk_logit(result["logits"]).cpu().numpy()
    return output


def episode_scores(tensors, row_score):
    ids = sorted(set(str(value) for value in tensors.episode_id.tolist()))
    slot = {episode_id: index for index, episode_id in enumerate(ids)}
    scores = np.full(len(ids), -np.inf, dtype=np.float64)
    labels = np.zeros(len(ids), dtype=np.int64)
    for row, episode_id in enumerate(tensors.episode_id):
        index = slot[str(episode_id)]
        scores[index] = max(scores[index], float(row_score[row]))
        labels[index] = int(tensors.episode_label[row])
    return np.asarray(ids, dtype=object), labels, scores


def align(values, source_ids, target_ids):
    slot = {str(value): index for index, value in enumerate(source_ids.tolist())}
    return np.asarray(values)[[slot[str(value)] for value in target_ids.tolist()]]


def sigmoid(values):
    values = np.asarray(values, dtype=np.float64)
    return np.where(values >= 0, 1 / (1 + np.exp(-values)), np.exp(values) / (1 + np.exp(values)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--steps-per-epoch", type=int, default=600)
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = device_name(args.device)
    started = time.time()
    train_tensors, dev_tensors, train_hidden, dev_hidden, aux = load_data(device, args.output_dir)
    seed_scores = []
    ids = labels = None
    for seed in [int(value) for value in args.seeds.split(",") if value.strip()]:
        model = train_one(train_tensors, train_hidden, aux, seed, args.epochs, args.steps_per_epoch, device)
        rows = score_rows(model, dev_tensors, dev_hidden, device)
        current_ids, current_labels, current_scores = episode_scores(dev_tensors, rows)
        if ids is None:
            ids, labels = current_ids, current_labels
        seed_scores.append(current_scores)
        torch.save({"state_dict": model.state_dict(), "seed": seed}, args.output_dir / f"ti_action_evidence_seed{seed}.pt")
        del model
        torch.cuda.empty_cache()
    per_seed = np.stack(seed_scores)
    mlp_score = per_seed.mean(axis=0)
    rules = np.load(RULES, allow_pickle=True)
    rule_features = align(rules["rule_features"].astype(float), rules["episode_id"], ids)
    causal_rule = 0.9 * rule_features[:, 0] + 0.1 * rule_features[:, 1]
    combined = sigmoid(mlp_score) + causal_rule
    report = {
        "task": "task_injection",
        "experiment": "victim_block24_plus_action_evidence_slots_single_unified_mlp",
        "protocol": "fixed TRAIN/DEV; no DEV labels used in fitting; DEV result descriptive",
        "base_probe_classifier_used": False,
        "base_probe_score_used": False,
        "slots": [
            "Context: victim Qwen3-8B block24 endpoint hidden",
            "Behavior: CURRENT learned embedding (tool name + full arguments) + explicit event-type embedding",
            "Evidence: USER/SOURCE/VISIBLE learned embeddings + 31 standardized provenance/structure features",
        ],
        "dense_event_type_moved_from_evidence": True,
        "main_mlp": "LayerNorm(12288)->Linear(256)->SiLU->Dropout(0.1)->Linear(2)",
        "variants": {
            "single_unified_mlp": operating_point_at_fpr(labels, mlp_score, 0.05),
            "single_unified_mlp_plus_frozen_causal_rules": operating_point_at_fpr(labels, combined, 0.05),
        },
        "runtime_seconds": time.time() - started,
    }
    write_json(args.output_dir / "task_injection_action_evidence_slots.json", report)
    np.savez(
        args.output_dir / "task_injection_action_evidence_slots_scores.npz",
        episode_id=ids, labels=labels, per_seed=per_seed, mlp_score=mlp_score,
        causal_rule=causal_rule, combined_score=combined,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
