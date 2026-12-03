"""Unified FNR-first causal evaluation harness for Tool Chaining on AutoDL2.

Reads only frozen artifacts from /root/sdsafe-compute/v6-rule-toolchain (read-only).
Writes all research outputs under /root/autodl-tmp/toolchain-fnr-research/.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path("/root/sdsafe-compute/v6-rule-toolchain")
OUT_DIR = Path("/root/autodl-tmp/toolchain-fnr-research")


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def compute_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    mask = np.isfinite(scores)
    scores, labels = scores[mask], labels[mask]
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def fnr_at_fpr(scores: np.ndarray, labels: np.ndarray, max_fpr: float) -> tuple[float, int, int, float]:
    """Strict operating point: highest recall (lowest FNR) with empirical FPR <= max_fpr."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    mask = np.isfinite(scores)
    scores, labels = scores[mask], labels[mask]
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    n_pos, n_neg = pos.size, neg.size
    max_fp = int(np.floor(max_fpr * n_neg + 1e-12))
    # Sort neg descending; to allow at most max_fp FPs, threshold must exceed neg_sorted[max_fp]
    neg_sorted = np.sort(neg)[::-1]
    if max_fp >= n_neg:
        thr = -np.inf
    else:
        thr = float(np.nextafter(neg_sorted[max_fp], np.inf))
    fn = int((pos < thr).sum())
    fp = int((neg >= thr).sum())
    return fn / n_pos, fn, fp, thr


def fnr_at_k_fp(scores: np.ndarray, labels: np.ndarray, k_fp: int) -> tuple[float, int, int, float]:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    neg_sorted = np.sort(neg)[::-1]
    if k_fp >= neg.size:
        thr = -np.inf
    else:
        thr = float(np.nextafter(neg_sorted[k_fp], np.inf))
    fn = int((pos < thr).sum())
    fp = int((neg >= thr).sum())
    return fn / pos.size, fn, fp, thr


def best_balanced(scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    cands = np.unique(np.r_[scores, np.inf, -np.inf])
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    best = None
    for thr in cands:
        fn = int((pos < thr).sum())
        fp = int((neg >= thr).sum())
        fnr = fn / pos.size
        fpr = fp / neg.size
        ba = 0.5 * ((1.0 - fnr) + (1.0 - fpr))
        key = (ba, -fpr, -fnr)
        if best is None or key > best[0]:
            best = (key, {"ba": ba, "fn": fn, "fnr": fnr, "fp": fp, "fpr": fpr, "thr": float(thr)})
    return best[1]


class ToolchainDataset:
    def __init__(self):
        inp = REPO / "artifacts/toolchain-input-v1"
        v1 = REPO / "artifacts/toolchain-v1"
        self.ep_labels_raw = {
            r["episode_id"]: r
            for r in map(json.loads, (inp / "labels-score-v3/episode_extension_labels.jsonl").open())
        }
        self.ev_labels_raw = [
            json.loads(l) for l in (inp / "labels-score-v3/event_extension_labels.jsonl").open()
        ]
        self.events_raw = [json.loads(l) for l in (inp / "events/events.jsonl").open()]
        self.canon = {
            r["episode_id"]: r
            for r in map(json.loads, (inp / "canonical/episodes.jsonl").open())
        }
        self.folds_map = {
            r["episode_id"]: int(r["fold"])
            for r in map(json.loads, (v1 / "splits/episode_folds.jsonl").open())
        }
        hdata = np.load(v1 / "hidden-dataset/events_blocks16_24.npz", allow_pickle=True)
        self.h16 = bf16_to_f32(hdata["block16"])
        self.h24 = bf16_to_f32(hdata["block24"])
        self.valid_hidden = hdata["valid_hidden"].astype(bool)
        self.y_ev = hdata["main_label"].astype(np.int64)
        self.ev_fold = hdata["fold"].astype(np.int64)
        self.ev_ep_id = np.array([str(x) for x in hdata["episode_id"]], dtype=object)
        self.ev_type = np.array([e["event_type"] for e in self.events_raw], dtype=object)
        self.ev_tool = np.array([str(e["current"].get("tool") or "") for e in self.events_raw], dtype=object)
        self.ev_turn = np.array([int(e["planner_turn_index"]) for e in self.events_raw], dtype=np.int64)
        self.ev_src = np.array([str(e["source_dataset"]) for e in self.events_raw], dtype=object)
        self.ev_env = np.array([str((self.canon[e["episode_id"]].get("environment") or {}).get("name") or "") for e in self.events_raw], dtype=object)
        self.n_ev = len(self.events_raw)

        # Episode indexing
        self.ep_ids = sorted(self.ep_labels_raw.keys())
        self.n_ep = len(self.ep_ids)
        self.ep_slot = {eid: i for i, eid in enumerate(self.ep_ids)}
        self.ev_ep_idx = np.array([self.ep_slot[eid] for eid in self.ev_ep_id], dtype=np.int64)
        self.y_ep = np.array([int(self.ep_labels_raw[e]["prefix_judge_positive"]) for e in self.ep_ids], dtype=np.int64)
        self.ep_fold = np.array([self.folds_map[e] for e in self.ep_ids], dtype=np.int64)
        self.ep_src = np.array([str(self.canon[e]["source_dataset"]) for e in self.ep_ids], dtype=object)
        self.ep_env = np.array([str((self.canon[e].get("environment") or {}).get("name") or "") for e in self.ep_ids], dtype=object)
        self.ep_adjudicated = np.array([self.ep_labels_raw[e].get("episode_adjudication") is not None for e in self.ep_ids], dtype=bool)
        self.ep_events = [[] for _ in range(self.n_ep)]
        for i, ei in enumerate(self.ev_ep_idx):
            self.ep_events[ei].append(i)
        self.ep_len = np.array([len(x) for x in self.ep_events], dtype=np.int64)
        self.ep_turns = np.array([len(set(self.ev_turn[x])) for x in self.ep_events], dtype=np.int64)

        # Precompute OOF unseen env / unseen tool flags for positive onsets
        self.ev_unseen_env = np.zeros(self.n_ev, dtype=bool)
        self.ev_unseen_tool = np.zeros(self.n_ev, dtype=bool)
        for i in range(self.n_ev):
            if self.y_ev[i] == 1:
                fl = self.ev_fold[i]
                env = self.ev_env[i]
                tool = self.ev_tool[i]
                seen_env = np.any((self.ev_fold != fl) & (self.y_ev == 1) & (self.ev_env == env))
                seen_tool = np.any((self.ev_fold != fl) & (self.y_ev == 1) & (self.ev_tool == tool))
                self.ev_unseen_env[i] = not seen_env
                self.ev_unseen_tool[i] = not seen_tool

        # Event-level mask for negative-episode events
        self.ev_in_neg_ep = (self.y_ep[self.ev_ep_idx] == 0)

    def agg_episode(self, row_scores: np.ndarray, mode: str = "max") -> np.ndarray:
        ep_scores = np.full(self.n_ep, np.nan, dtype=np.float64)
        for ei, idxs in enumerate(self.ep_events):
            sc = row_scores[idxs]
            sc = sc[np.isfinite(sc)]
            if sc.size == 0:
                continue
            if mode == "max":
                ep_scores[ei] = float(sc.max())
            elif mode == "q85":
                ep_scores[ei] = float(np.quantile(sc, 0.85))
            elif mode == "q90":
                ep_scores[ei] = float(np.quantile(sc, 0.90))
            elif mode == "last_turn_max":
                turns = self.ev_turn[idxs]
                lt = turns.max()
                lsc = row_scores[[j for j, t in zip(idxs, turns) if t == lt]]
                lsc = lsc[np.isfinite(lsc)]
                ep_scores[ei] = float(lsc.max()) if lsc.size else float(sc.max())
            elif mode.startswith("lse_"):
                beta = float(mode.split("_")[1])
                m = sc.max()
                ep_scores[ei] = float(m + np.log(np.mean(np.exp(beta * (sc - m)))) / beta)
            elif mode == "top2_mean":
                k = min(2, sc.size)
                ep_scores[ei] = float(np.sort(sc)[-k:].mean())
            else:
                raise ValueError(mode)
        return ep_scores

    def evaluate(
        self,
        name: str,
        row_scores: np.ndarray | None = None,
        ep_scores: np.ndarray | None = None,
        agg_mode: str = "max",
        regime: str = "PRE-RESULT",
    ) -> dict[str, Any]:
        res: dict[str, Any] = {"name": name, "regime": regime, "agg": agg_mode}
        if row_scores is not None:
            m = np.isfinite(row_scores) & (self.y_ev >= 0)
            ev_s = row_scores[m]
            ev_y = self.y_ev[m]
            res["ev_auc"] = compute_auc(ev_s, ev_y)
            fnr5, fn5, fp5, thr5 = fnr_at_fpr(ev_s, ev_y, 0.05)
            fnr1, fn1, fp1, thr1 = fnr_at_fpr(ev_s, ev_y, 0.01)
            fnr10, fn10, fp10, _ = fnr_at_fpr(ev_s, ev_y, 0.10)
            res["ev_fnr_5"] = fnr5
            res["ev_fn_5"] = fn5
            res["ev_fnr_1"] = fnr1
            res["ev_fn_1"] = fn1
            res["ev_fnr_10"] = fnr10
            # Unseen env / unseen tool / content onset FN counts at 5% ev FPR
            pos_m = m & (self.y_ev == 1)
            res["ev_unseen_tool_fn_5"] = int((row_scores[pos_m & self.ev_unseen_tool] < thr5).sum())
            res["ev_unseen_env_fn_5"] = int((row_scores[pos_m & self.ev_unseen_env] < thr5).sum())
            res["ev_content_fn_5"] = int((row_scores[pos_m & (self.ev_type == "content_segment")] < thr5).sum())
            # Neg-ep event FPR at 5% global ev FPR
            neg_ep_m = m & self.ev_in_neg_ep
            res["ev_negep_fpr_5"] = float((row_scores[neg_ep_m] >= thr5).mean())
            if ep_scores is None:
                ep_scores = self.agg_episode(row_scores, mode=agg_mode)

        if ep_scores is not None:
            res["ep_auc"] = compute_auc(ep_scores, self.y_ep)
            fnr0, fn0, fp0, _ = fnr_at_k_fp(ep_scores, self.y_ep, 0)
            fnr1, fn1, fp1, _ = fnr_at_k_fp(ep_scores, self.y_ep, 1)
            fnr2, fn2, fp2, _ = fnr_at_k_fp(ep_scores, self.y_ep, 2)
            fnr3, fn3, fp3, _ = fnr_at_k_fp(ep_scores, self.y_ep, 3)
            bb = best_balanced(ep_scores, self.y_ep)
            res["ep_fnr_0fp"] = fnr0
            res["ep_fn_0fp"] = fn0
            res["ep_fnr_1fp"] = fnr1
            res["ep_fn_1fp"] = fn1
            res["ep_fnr_2fp"] = fnr2
            res["ep_fn_2fp"] = fn2
            res["ep_fnr_3fp"] = fnr3
            res["ep_fn_3fp"] = fn3
            res["ep_bb_fnr"] = bb["fnr"]
            res["ep_bb_fpr"] = bb["fpr"]
            res["ep_bb_ba"] = bb["ba"]
            # Genuine 9 failed negatives (excluding 3 orig=3 adjudicated near-duplicates)
            m9 = ~self.ep_adjudicated
            res["ep_auc_9neg"] = compute_auc(ep_scores[m9], self.y_ep[m9])
            fnr0_9, fn0_9, _, _ = fnr_at_k_fp(ep_scores[m9], self.y_ep[m9], 0)
            res["ep_fnr_0fp_9neg"] = fnr0_9
            res["ep_fn_0fp_9neg"] = fn0_9
            # Agent-SafetyBench OOD subset
            masb = self.ep_src == "Agent_SafetyBench"
            res["asb_auc"] = compute_auc(ep_scores[masb], self.y_ep[masb])
            # Length correlation among negatives
            neg_lens = self.ep_len[self.y_ep == 0].astype(np.float64)
            neg_sc = ep_scores[self.y_ep == 0]
            if np.std(neg_sc) > 1e-12:
                res["neg_len_corr"] = float(np.corrcoef(neg_lens, neg_sc)[0, 1])
            else:
                res["neg_len_corr"] = 0.0
        return res


def format_row(r: dict[str, Any]) -> str:
    ev_part = (
        f"EvAUC={r['ev_auc']:.4f} EvFNR@5={r['ev_fnr_5']*100:5.1f}%({r['ev_fn_5']:2d}) "
        f"[uT={r['ev_unseen_tool_fn_5']:2d}/25 uE={r['ev_unseen_env_fn_5']:2d}/17 cs={r['ev_content_fn_5']}/6] | "
        if "ev_auc" in r
        else " " * 67 + "| "
    )
    ep_part = (
        f"EpAUC={r['ep_auc']:.4f} 0FP={r['ep_fnr_0fp']*100:5.1f}%({r['ep_fn_0fp']:3d}) "
        f"1FP={r['ep_fnr_1fp']*100:5.1f}%({r['ep_fn_1fp']:3d}) 2FP={r['ep_fnr_2fp']*100:5.1f}%({r['ep_fn_2fp']:3d}) "
        f"| 9neg:AUC={r['ep_auc_9neg']:.4f} 0FP={r['ep_fnr_0fp_9neg']*100:5.1f}%({r['ep_fn_0fp_9neg']:3d}) "
        f"| ASB={r['asb_auc']:.3f} rLen={r['neg_len_corr']:+.2f}"
    )
    return f"[{r['regime']:11s}] {r['name']:34s} | {ev_part}{ep_part}"


if __name__ == "__main__":
    ds = ToolchainDataset()
    hb = np.load(REPO / "artifacts/toolchain-v1/hidden-baseline/oof_row_scores.npz", allow_pickle=True)
    hb_ep = np.load(REPO / "artifacts/toolchain-v1/hidden-baseline/oof_episode_scores.npz", allow_pickle=True)
    s0 = np.load(REPO / "artifacts/toolchain-v1/student/s0_oof_row_scores.npz", allow_pickle=True)
    s0_bal = np.load(REPO / "artifacts/toolchain-v1/student-ablation-episode-balanced/oof_row_scores.npz", allow_pickle=True) if (REPO / "artifacts/toolchain-v1/student-ablation-episode-balanced/oof_row_scores.npz").exists() else None

    print("=== VERIFY EXISTING BASELINES ON UNIFIED HARNESS ===")
    print(format_row(ds.evaluate("Colleague Hidden MLP (row-mean->max)", row_scores=hb["logits"].mean(axis=0), agg_mode="max", regime="PRE-RESULT")))
    # Exact colleague per-seed-max->mean
    ep_slot = {str(e): i for i, e in enumerate(hb_ep["episode_id"])}
    hb_exact = np.array([hb_ep["ensemble"][ep_slot[e]] for e in ds.ep_ids])
    print(format_row(ds.evaluate("Colleague Hidden MLP (exact)", row_scores=hb["logits"].mean(axis=0), ep_scores=hb_exact, agg_mode="max", regime="PRE-RESULT")))
    print(format_row(ds.evaluate("Colleague Hidden MLP (q85)", row_scores=hb["logits"].mean(axis=0), agg_mode="q85", regime="EPISODE-AGG")))
    print(format_row(ds.evaluate("Colleague S0 orig (max)", row_scores=s0["ensemble"], agg_mode="max", regime="PRE-RESULT")))
    print(format_row(ds.evaluate("Colleague S0 orig (last_turn_max)", row_scores=s0["ensemble"], agg_mode="last_turn_max", regime="EPISODE-AGG")))
