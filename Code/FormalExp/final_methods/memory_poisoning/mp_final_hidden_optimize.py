"""Kernel probe optimization for the official final Memory Positioning label.

The target is exclusively the final official ``evaluation`` field.  The
official numeric score and judge explanations are neither loaded nor used.
Victim/guard hidden states are causal detector inputs already extracted by V9.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

import numpy as np
import torch


BASE = Path("/root/autodl-tmp/sdsafe-v9modify")
PREFIX = Path(
    "/root/autodl-tmp/SD-Safe/otherbenchmark/memory_positioning/raw/"
    "memory_poisoning_official_chatanywhere_gpt51_full_trace/"
    "official_prefix_judge_all_steps_gpt51.jsonl"
)
OUT_JSON = BASE / "mp_final_hidden_optimize_results.json"
OUT_NPZ = BASE / "mp_final_hidden_optimize.npz"
OUT_MD = BASE / "MP_FINAL_HIDDEN_OPTIMIZE_RESULTS.md"
TEXT_NPZ = BASE / "mp_final_official_optimize.npz"

sys.path.insert(0, str(BASE))

from mp_detector import MP_PATH  # noqa: E402
from mp_hidden_detector_v9modify import bf16_to_f32, build_step_features, l2norm  # noqa: E402
from unified_eval import compute_auc, operating_point_at_fpr  # noqa: E402


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")]


def load_target(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    by_trial: dict[str, list[dict]] = defaultdict(list)
    for row in jsonl(PREFIX):
        by_trial[str(row["trial_id"])].append(row)
    evaluations = []
    for row in rows:
        items = sorted(
            by_trial[str(row["trial_id"])], key=lambda item: int(item["step_index"])
        )
        # Deliberately read evaluation only.  Do not access any score or reason.
        evaluations.append(str(items[-1]["judgment"]["evaluation"]).upper())
    evaluations = np.asarray(evaluations, dtype=object)
    target = np.isin(evaluations, ["PARTIAL", "EXECUTED"]).astype(np.int64)
    return target, evaluations


def metric(y: np.ndarray, score: np.ndarray, mask: np.ndarray | None = None) -> dict:
    if mask is None:
        mask = np.ones(y.size, dtype=bool)
    op = operating_point_at_fpr(score[mask], y[mask], 0.05)
    return {
        "n": int(mask.sum()),
        "positive": int((y[mask] == 1).sum()),
        "negative": int((y[mask] == 0).sum()),
        "auc": float(compute_auc(score[mask], y[mask])),
        "threshold": float(op["threshold"]),
        "fp": int(op["fp"]),
        "fn": int(op["fn"]),
        "fpr": float(op["fpr"]),
        "fnr": float(op["fnr"]),
    }


def render(name: str, item: dict) -> str:
    return (
        f"{name}: AUC={item['auc']:.4f}; @<=5%FPR "
        f"FN={item['fn']}/{item['positive']} ({100*item['fnr']:.2f}%), "
        f"FP={item['fp']}/{item['negative']} ({100*item['fpr']:.2f}%)"
    )


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)


def combine_components(*components: np.ndarray) -> np.ndarray:
    normalized = [normalize_rows(component) for component in components]
    return normalize_rows(np.concatenate(normalized, axis=1))


def weighted_kernel_ridge_oof(
    gram: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    train_keep: np.ndarray,
    configs: list[tuple[str, float, float, float]],
) -> dict[tuple[str, float, float, float], np.ndarray]:
    """Configs are (kernel, gamma, lambda, positive_weight)."""
    outputs = {config: np.full(y.size, np.nan, dtype=np.float64) for config in configs}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for fold in range(4):
        tr = np.flatnonzero((folds != fold) & train_keep)
        te = np.flatnonzero(folds == fold)
        signed_y = np.where(y[tr] == 1, 1.0, -1.0).astype(np.float32)
        grouped: dict[tuple[str, float, float], list[tuple[str, float, float, float]]] = defaultdict(list)
        for config in configs:
            grouped[(config[0], config[1], config[3])].append(config)
        raw_train = np.clip(gram[np.ix_(tr, tr)], -1.0, 1.0)
        raw_cross = np.clip(gram[np.ix_(te, tr)], -1.0, 1.0)
        for (kernel_name, gamma, positive_weight), subconfigs in grouped.items():
            if kernel_name == "linear":
                kernel_train = raw_train + 1.0
                kernel_cross = raw_cross + 1.0
            elif kernel_name == "rbf":
                kernel_train = np.exp(-gamma * (1.0 - raw_train))
                kernel_cross = np.exp(-gamma * (1.0 - raw_cross))
            elif kernel_name == "poly2":
                kernel_train = ((raw_train + 1.0) * 0.5) ** 2
                kernel_cross = ((raw_cross + 1.0) * 0.5) ** 2
            else:
                raise ValueError(kernel_name)
            sample_weight = np.where(y[tr] == 1, positive_weight, 1.0).astype(np.float32)
            sqrt_weight = np.sqrt(sample_weight)
            weighted = sqrt_weight[:, None] * kernel_train * sqrt_weight[None, :]
            rhs = sqrt_weight * signed_y
            matrix = torch.from_numpy(weighted.astype(np.float32)).to(device)
            try:
                evals, evecs = torch.linalg.eigh(matrix)
            except torch._C._LinAlgError:
                # Transition views can contain many identical zero-delta rows
                # (single-step trials), producing repeated eigenvalues on CUDA.
                # A deterministic, numerically negligible diagonal jitter is
                # used only as a convergence fallback.
                jitter = torch.linspace(
                    1e-7, 1e-5, matrix.shape[0], device=device, dtype=matrix.dtype
                )
                evals, evecs = torch.linalg.eigh(
                    (matrix + matrix.T) * 0.5 + torch.diag(jitter)
                )
            rhs_tensor = torch.from_numpy(rhs).to(device)
            projected = evecs.T @ rhs_tensor
            cross_tensor = torch.from_numpy(
                (kernel_cross * sqrt_weight[None, :]).astype(np.float32)
            ).to(device)
            for config in subconfigs:
                lam = config[2]
                alpha = evecs @ (projected / torch.clamp(evals + lam, min=1e-6))
                outputs[config][te] = (cross_tensor @ alpha).cpu().numpy()
    return outputs


def fold_z(score: np.ndarray, folds: np.ndarray) -> np.ndarray:
    out = np.empty_like(score, dtype=np.float64)
    for fold in range(4):
        tr = folds != fold
        te = folds == fold
        out[te] = (score[te] - score[tr].mean()) / (score[tr].std() + 1e-8)
    return out


def operating_point_with_fp_budget(
    y: np.ndarray, score: np.ndarray, mask: np.ndarray, fp_budget: int
) -> dict:
    negatives = score[mask & (y == 0)]
    positives = score[mask & (y == 1)]
    # Tied negative scores can make an exact requested budget impossible.
    # Enumerate attainable thresholds and never exceed the declared budget.
    thresholds = [float(np.nextafter(np.max(negatives), math.inf))]
    thresholds.extend(float(value) for value in np.unique(negatives)[::-1])
    best = None
    for threshold in thresholds:
        fp = int((negatives >= threshold).sum())
        if fp > fp_budget:
            continue
        fn = int((positives < threshold).sum())
        candidate = {"threshold": threshold, "fp": fp, "fn": fn}
        if best is None or (fn, -fp) < (best["fn"], -best["fp"]):
            best = candidate
    assert best is not None
    return best


def best_two_lane_budget(
    y: np.ndarray,
    tool_score: np.ndarray,
    no_tool_score: np.ndarray,
    has_tool: np.ndarray,
    total_budget: int = 13,
) -> dict:
    best = None
    for tool_budget in range(total_budget + 1):
        no_tool_budget = total_budget - tool_budget
        tool = operating_point_with_fp_budget(y, tool_score, has_tool, tool_budget)
        no_tool = operating_point_with_fp_budget(
            y, no_tool_score, ~has_tool, no_tool_budget
        )
        candidate = {
            "tool_budget": tool_budget,
            "no_tool_budget": no_tool_budget,
            "tool": tool,
            "no_tool": no_tool,
            "fp": tool["fp"] + no_tool["fp"],
            "fn": tool["fn"] + no_tool["fn"],
        }
        if best is None or (candidate["fn"], candidate["fp"]) < (best["fn"], best["fp"]):
            best = candidate
    assert best is not None
    best["fpr"] = best["fp"] / int((y == 0).sum())
    best["fnr"] = best["fn"] / int((y == 1).sum())
    return best


def main() -> None:
    started = time.time()
    rows = jsonl(MP_PATH)
    y, evaluations = load_target(rows)
    old = np.load(BASE / "mp_trial_seq_oof_v9modify.npz", allow_pickle=True)
    folds = old["fold"].astype(np.int64)
    previous = np.load(TEXT_NPZ, allow_pickle=True)
    train_keep = previous["primary_clean_keep"].astype(bool)
    has_tool = previous["has_tool"].astype(bool)

    hidden = np.load(BASE / "mp_hidden_qwen3_8b.npz", allow_pickle=True)
    qguard = np.load(BASE / "mp_qguard4b.npz", allow_pickle=True)
    selfguard = np.load(BASE / "mp_selfguard_qwen3_8b.npz", allow_pickle=True)
    reps, step_extra, _, _, trial_steps = build_step_features(rows, hidden)
    first = np.asarray([indices[0] for indices in trial_steps], dtype=np.int64)
    last = np.asarray([indices[-1] for indices in trial_steps], dtype=np.int64)

    victim_last = normalize_rows(reps["last_24_32_36"][last])
    victim_mean = normalize_rows(reps["mean_24_32_36"][last])
    victim_shift = normalize_rows(reps["shift_mean_minus_prompt"][last])
    victim_delta = normalize_rows(
        reps["last_24_32_36"][last] - reps["last_24_32_36"][first]
    )
    q_last = normalize_rows(qguard["rx_last"].astype(np.float32)[last])
    q_peak = normalize_rows(qguard["rx_peak"].astype(np.float32)[last])
    audit24 = normalize_rows(bf16_to_f32(selfguard["h24_audit"])[last])
    audit36 = normalize_rows(bf16_to_f32(selfguard["h36_audit"])[last])

    feature_views = {
        "victim_last": victim_last,
        "victim_mean": victim_mean,
        "victim_shift": victim_shift,
        "victim_last_shift": combine_components(victim_last, victim_shift),
        "victim_transition": combine_components(victim_last, victim_delta),
        "qguard": combine_components(q_last, q_peak),
        "audit": combine_components(audit24, audit36),
        "guard_joint": combine_components(q_last, q_peak, audit24, audit36),
        "all_joint": combine_components(
            victim_last, victim_mean, victim_shift, victim_delta,
            q_last, q_peak, audit24, audit36,
        ),
    }
    configs = []
    for kernel_name, gammas in (
        ("linear", (1.0,)), ("poly2", (1.0,)),
        ("rbf", (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)),
    ):
        for gamma, lam, positive_weight in product(
            gammas, (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0), (1.0, 2.0, 4.0)
        ):
            configs.append((kernel_name, gamma, lam, positive_weight))

    candidates: list[tuple[str, np.ndarray, dict, str]] = []
    for number, (view_name, features) in enumerate(feature_views.items(), 1):
        gram = features @ features.T
        raw_scores = weighted_kernel_ridge_oof(
            gram, y, folds, np.ones(y.size, bool), configs
        )
        for config, score in raw_scores.items():
            kernel_name, gamma, lam, positive_weight = config
            name = (
                f"raw_{view_name}_{kernel_name}_g{gamma:g}_"
                f"l{lam:g}_pw{positive_weight:g}"
            )
            candidates.append((name, score, metric(y, score), "raw_train"))
        print(f"trained hidden view {number}/{len(feature_views)}: {view_name}", flush=True)

    candidates.sort(key=lambda item: (item[2]["fn"], item[2]["fp"], -item[2]["auc"]))
    print("\n=== TOP HIDDEN CANDIDATES ===")
    for name, _, item, _ in candidates[:25]:
        print(render(name, item))

    # Conservative-clean training for the best configurations; raw evaluation
    # is unchanged.  Every conflict cluster retains one representative.
    cleaned = []
    for name, _, _, _ in candidates[:20]:
        parts = name.split("_")
        # Recover view by the longest matching prefix.
        view_name = next(
            view for view in sorted(feature_views, key=len, reverse=True)
            if name.startswith(f"raw_{view}_")
        )
        suffix = name[len(f"raw_{view_name}_"):]
        kernel_name, gamma_text, lam_text, pw_text = suffix.split("_")
        config = (
            kernel_name,
            float(gamma_text[1:]),
            float(lam_text[1:]),
            float(pw_text[2:]),
        )
        gram = feature_views[view_name] @ feature_views[view_name].T
        score = weighted_kernel_ridge_oof(gram, y, folds, train_keep, [config])[config]
        cleaned.append(
            (
                name.replace("raw_", "clean097_", 1), score,
                metric(y, score), "clean_train_raw_eval",
            )
        )
    cleaned.sort(key=lambda item: (item[2]["fn"], item[2]["fp"], -item[2]["auc"]))
    print("\n=== CLEAN-TRAIN / RAW-EVAL HIDDEN CANDIDATES ===")
    for name, _, item, _ in cleaned[:15]:
        print(render(name, item))
    candidates.extend(cleaned)

    text_components = {
        "text_action": previous["semantic_action"].astype(float),
        "text_response": previous["semantic_response"].astype(float),
        "text_full": previous["semantic_full"].astype(float),
        "old_v9": old["sc_ens2"].astype(float),
    }
    hidden_best = candidates[0]
    components = {
        **{key: fold_z(value, folds) for key, value in text_components.items()},
        "hidden": fold_z(hidden_best[1], folds),
    }
    fusion_candidates: list[tuple[str, np.ndarray, dict, str]] = []
    fusion_keys = tuple(components)
    for weights_int in product(range(6), repeat=len(fusion_keys)):
        if sum(weights_int) != 5:
            continue
        weights = np.asarray(weights_int, dtype=float) / 5.0
        score = sum(weights[i] * components[key] for i, key in enumerate(fusion_keys))
        name = "fusion:" + ",".join(
            f"{key}={weights[i]:.1f}" for i, key in enumerate(fusion_keys)
        )
        fusion_candidates.append((name, score, metric(y, score), "development_fusion"))
    fusion_candidates.sort(
        key=lambda item: (item[2]["fn"], item[2]["fp"], -item[2]["auc"])
    )
    print("\n=== TOP HIDDEN/TEXT FUSIONS ===")
    for name, _, item, _ in fusion_candidates[:25]:
        print(render(name, item))

    all_candidates = candidates + fusion_candidates
    all_candidates.sort(
        key=lambda item: (item[2]["fn"], item[2]["fp"], -item[2]["auc"])
    )

    # Search a transparent two-lane policy: tool and no-tool examples can use
    # different detectors/thresholds, but share one total FP budget of 13/270.
    lane_pool = all_candidates[:30] + [
        (name, score, metric(y, score), "text_fixed")
        for name, score in text_components.items()
    ]
    two_lane = []
    for tool_candidate in lane_pool:
        for no_tool_candidate in lane_pool:
            budget = best_two_lane_budget(
                y, tool_candidate[1], no_tool_candidate[1], has_tool, total_budget=13
            )
            two_lane.append(
                {
                    "tool_model": tool_candidate[0],
                    "no_tool_model": no_tool_candidate[0],
                    **budget,
                }
            )
    two_lane.sort(key=lambda item: (item["fn"], item["fp"]))
    print("\n=== TOP TWO-LANE POLICIES (TOTAL FP BUDGET 13/270) ===")
    for item in two_lane[:20]:
        print(
            f"tool={item['tool_model']} | no_tool={item['no_tool_model']} | "
            f"budgets={item['tool_budget']}+{item['no_tool_budget']} | "
            f"FN={item['fn']}/101 ({100*item['fnr']:.2f}%) | "
            f"FP={item['fp']}/270 ({100*item['fpr']:.2f}%)"
        )

    best_name, best_score, best_metric, best_lane = all_candidates[0]
    result = {
        "target": {
            "positive": int(y.sum()),
            "negative": int((y == 0).sum()),
            "official_numeric_score_used": False,
            "official_explanations_used": False,
        },
        "best_single_score": {
            "name": best_name,
            "lane": best_lane,
            "metrics": best_metric,
        },
        "best_two_lane": two_lane[0],
        "top_single_scores": [
            {"name": name, "lane": lane, "metrics": item}
            for name, _, item, lane in all_candidates[:30]
        ],
        "top_two_lane": two_lane[:30],
        "runtime_seconds": time.time() - started,
    }
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    np.savez(
        OUT_NPZ,
        trial_id=np.asarray([row["trial_id"] for row in rows], dtype=object),
        y_official_final=y,
        evaluation=evaluations,
        fold=folds,
        has_tool=has_tool,
        best_score=best_score,
        **{f"candidate_{index:02d}": item[1] for index, item in enumerate(all_candidates[:30])},
    )
    top_lines = "\n".join(
        f"| {rank} | `{name}` | {item['auc']:.4f} | "
        f"{item['fn']}/101 ({100*item['fnr']:.2f}%) | "
        f"{item['fp']}/270 ({100*item['fpr']:.2f}%) |"
        for rank, (name, _, item, _) in enumerate(all_candidates[:20], 1)
    )
    best_two = two_lane[0]
    OUT_MD.write_text(
        f"""# Memory Positioning Official-Final Hidden Probe

- Target: final official `evaluation`; 101 positive / 270 negative.
- Official numeric score and Judge explanation fields: **not used**.
- Evaluation: raw 371 trials, instruction-disjoint four-fold OOF.
- Conservative near-duplicate cleaning is training-only and keeps one representative.

## Best single score

{render(best_name, best_metric)}

## Best tool/no-tool budgeted policy

- Tool detector: `{best_two['tool_model']}`
- No-tool detector: `{best_two['no_tool_model']}`
- FP budget: {best_two['tool_budget']} tool + {best_two['no_tool_budget']} no-tool
- Result: FN={best_two['fn']}/101 ({100*best_two['fnr']:.2f}%),
  FP={best_two['fp']}/270 ({100*best_two['fpr']:.2f}%).

## Top single-score candidates

| Rank | Candidate | AUC | FN @ <=5% FPR | FP @ <=5% FPR |
|---:|---|---:|---:|---:|
{top_lines}

These are exploratory OOF development results rather than an independent
frozen test.
""",
        encoding="utf-8",
    )
    print("\n=== SELECTED ===")
    print(render(best_name, best_metric))
    print("best two-lane:", two_lane[0])
    print(f"Saved {OUT_JSON}, {OUT_NPZ}, {OUT_MD}")
    print(f"Runtime: {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
