"""Common model and metrics for the stage-1 unified-MLP experiments."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


INPUT_DIM = 12_288
HIDDEN_DIM = 256
DROPOUT = 0.1


class UnifiedMLP(nn.Module):
    """The fixed main MLP used without architectural changes on every task."""

    def __init__(self, input_dim: int = INPUT_DIM) -> None:
        super().__init__()
        if input_dim != INPUT_DIM:
            raise ValueError(f"stage-1 input_dim must be {INPUT_DIM}, got {input_dim}")
        self.norm = nn.LayerNorm(INPUT_DIM)
        self.linear1 = nn.Linear(INPUT_DIM, HIDDEN_DIM)
        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(DROPOUT)
        self.linear2 = nn.Linear(HIDDEN_DIM, 2)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.activation(self.linear1(self.norm(features)))
        logits = self.linear2(self.dropout(hidden))
        return logits, hidden


def risk_logit(logits: torch.Tensor) -> torch.Tensor:
    return logits[:, 1] - logits[:, 0]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def auc_np(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(scores)
    labels, scores = labels[finite], scores[finite]
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if not pos.size or not neg.size:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def operating_point_at_fpr(
    labels: np.ndarray,
    scores: np.ndarray,
    max_fpr: float = 0.05,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if mask is None:
        mask = np.ones(labels.size, dtype=bool)
    mask = np.asarray(mask, dtype=bool) & np.isfinite(scores) & (labels >= 0)
    y, score = labels[mask], scores[mask]
    pos, neg = score[y == 1], score[y == 0]
    if not pos.size or not neg.size:
        raise ValueError("operating point requires positive and negative examples")
    max_fp = int(math.floor(max_fpr * neg.size + 1e-12))
    neg_desc = np.sort(neg)[::-1]
    threshold = -np.inf if max_fp >= neg.size else float(np.nextafter(neg_desc[max_fp], np.inf))
    pred = score >= threshold
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    return {
        "n": int(y.size),
        "positive": int(pos.size),
        "negative": int(neg.size),
        "auc": auc_np(y, score),
        "max_fpr": float(max_fpr),
        "threshold": threshold,
        "fp": fp,
        "fn": fn,
        "fpr": fp / int(neg.size),
        "fnr": fn / int(pos.size),
    }


def top_push_loss(
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    negative_fraction: float = 0.08,
    minimum_negatives: int = 12,
    margin: float = 1.0,
) -> torch.Tensor:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return scores.sum() * 0.0
    k = min(neg.numel(), max(minimum_negatives, int(math.ceil(negative_fraction * neg.numel()))))
    hard_neg = torch.topk(neg, k).values
    return torch.nn.functional.softplus(hard_neg[None, :] - pos[:, None] + margin).mean()


def aggregate_max(row_scores: np.ndarray, row_episode: np.ndarray, n_episodes: int) -> np.ndarray:
    output = np.full(n_episodes, -np.inf, dtype=np.float64)
    finite = np.isfinite(row_scores)
    np.maximum.at(output, row_episode[finite], row_scores[finite])
    return output


def bf16_to_f32(values: np.ndarray) -> np.ndarray:
    return (np.asarray(values, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def l2_normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def device_name(requested: str) -> str:
    if requested.startswith("cuda") and torch.cuda.is_available():
        return requested
    return "cpu"
