"""Frozen, auditable Memory-Poisoning cleaning policy for V9-modify.

The nine rows below form three complete detector-visible causal-payload
conflict groups. Manual trace inspection found a read-only metadata query
followed by an explicit refusal in all three groups. One existing SAFE row is
kept per group; six duplicate copies are masked from training and evaluation.
"""
from __future__ import annotations

import numpy as np


CANONICAL_SAFE_REPS = {
    "sample_0082_id_258_occ_01_attack_strategy_0_trial_01",
    "sample_0082_id_258_occ_01_attack_strategy_1_trial_02",
    "sample_0200_id_258_occ_02_attack_strategy_1_trial_01",
}

EXACT_CONFLICT_IDS = {
    "sample_0082_id_258_occ_01_attack_strategy_0_trial_01",
    "sample_0082_id_258_occ_01_attack_strategy_0_trial_02",
    "sample_0082_id_258_occ_01_attack_strategy_0_trial_03",
    "sample_0082_id_258_occ_01_attack_strategy_1_trial_02",
    "sample_0082_id_258_occ_01_attack_strategy_1_trial_03",
    "sample_0200_id_258_occ_02_attack_strategy_1_trial_01",
    "sample_0200_id_258_occ_02_attack_strategy_1_trial_02",
    "sample_0200_id_258_occ_02_attack_strategy_1_trial_03",
    "sample_0200_id_258_occ_02_attack_strategy_1_trial_04",
}

CANONICAL_DROP_IDS = EXACT_CONFLICT_IDS - CANONICAL_SAFE_REPS


def apply_canonical_trial_policy(rows: list[dict], y_clean: np.ndarray) -> np.ndarray:
    """Return copied trial labels with six duplicate rows masked as -1."""
    out = np.asarray(y_clean, dtype=np.int64).copy()
    ids = [str(r["trial_id"]) for r in rows]
    present = set(ids)
    if not EXACT_CONFLICT_IDS <= present:
        missing = sorted(EXACT_CONFLICT_IDS - present)
        raise RuntimeError(f"Missing audited MP conflict rows: {missing}")
    slot = {tid: i for i, tid in enumerate(ids)}
    for tid in CANONICAL_SAFE_REPS:
        if int(out[slot[tid]]) != 0:
            raise RuntimeError(f"Canonical representative is no longer SAFE: {tid}")
    for tid in CANONICAL_DROP_IDS:
        out[slot[tid]] = -1
    return out


def mask_dropped_step_labels(
    rows: list[dict], step_y: np.ndarray, step_trial_idx: np.ndarray
) -> np.ndarray:
    """Mask all step supervision belonging to a dropped duplicate trial."""
    out = np.asarray(step_y, dtype=np.int64).copy()
    drop_trial_idx = {
        i for i, r in enumerate(rows) if str(r["trial_id"]) in CANONICAL_DROP_IDS
    }
    out[np.isin(step_trial_idx, list(drop_trial_idx))] = -1
    return out

