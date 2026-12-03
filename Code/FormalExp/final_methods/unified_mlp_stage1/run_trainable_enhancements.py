"""Stage-3: add the remaining legal learned branches around the unified MLP.

This runner intentionally does not tune mixture weights on the evaluation labels.
Weights are inherited from the frozen original methods.  The known Tool Chaining
single-sample parser rescue is never loaded.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT.parent
STAGE1 = BUNDLE / "unified_mlp_stage1"
V9 = Path("/root/autodl-tmp/sdsafe-v9modify")
V6P = Path("/root/sdsafe-compute/v6-param/artifacts")
V6R = Path("/root/sdsafe-compute/v6-rule/artifacts/rule-v2")
TC_OUT = Path("/root/autodl-tmp/toolchain-fnr-research")

sys.path.insert(0, str(STAGE1))
sys.path.insert(0, str(BUNDLE / "tool_chaining/dependencies"))

from common import device_name, operating_point_at_fpr, write_json  # noqa: E402
from eval_harness import ToolchainDataset  # noqa: E402
from run_tool_chaining import execution_flags  # noqa: E402
import run_task_injection as ti  # noqa: E402


def fold_z(score: np.ndarray, fold: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=np.float64)
    fold = np.asarray(fold, dtype=np.int64)
    output = np.full(score.shape, np.nan, dtype=np.float64)
    valid = np.isfinite(score)
    for current in sorted(set(fold.tolist())):
        train = valid & (fold != current)
        test = valid & (fold == current)
        mean = float(score[train].mean())
        std = float(score[train].std()) + 1e-8
        output[test] = (score[test] - mean) / std
    return output


def align(values: np.ndarray, source_ids: np.ndarray, target_ids: np.ndarray) -> np.ndarray:
    slot = {str(item): index for index, item in enumerate(source_ids.tolist())}
    if set(slot) != set(map(str, target_ids.tolist())):
        raise RuntimeError("episode/trial ID sets differ")
    return np.asarray(values)[[slot[str(item)] for item in target_ids.tolist()]]


def sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.where(
        values >= 0,
        1.0 / (1.0 + np.exp(-values)),
        np.exp(values) / (1.0 + np.exp(values)),
    )


def task_injection(device: str) -> tuple[dict, dict[str, np.ndarray]]:
    mlp = np.load(STAGE1 / "results/formal/task_injection_unified_mlp_scores.npz", allow_pickle=True)
    ids = np.asarray([str(item) for item in mlp["episode_id"]], dtype=object)
    labels = mlp["labels"].astype(np.int64)
    mlp_dev = mlp["ensemble"].astype(np.float64)

    # Score TRAIN with the already-fitted unified MLP checkpoints.  Labels are not
    # used here: this only freezes the score scale used by the equal fusion.
    train_tensors, _, _ = ti.load_tensors(device)
    train_seed_scores = []
    train_ids = None
    for seed in (0, 1, 2):
        model = ti.TaskInjectionUnified().to(device)
        checkpoint = torch.load(
            STAGE1 / f"results/formal/task_injection_unified_mlp_seed{seed}.pt",
            map_location=device,
            weights_only=False,
        )
        model.load_state_dict(checkpoint["state_dict"])
        row_score = ti.score_rows(model, train_tensors, device=device)
        current_ids, _, current_score = ti.episode_scores(train_tensors, row_score)
        if train_ids is None:
            train_ids = current_ids
        elif not np.array_equal(train_ids, current_ids):
            raise RuntimeError("Task Injection TRAIN episode order changed across seeds")
        train_seed_scores.append(current_score)
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    train_ensemble = np.stack(train_seed_scores, axis=0).mean(axis=0)
    mlp_mean = float(train_ensemble.mean())
    mlp_std = float(train_ensemble.std()) + 1e-8
    mlp_z = (mlp_dev - mlp_mean) / mlp_std

    rules = np.load(V6R / "scores_dev.npz", allow_pickle=True)
    rule_ids = np.asarray([str(item) for item in rules["episode_id"]], dtype=object)
    rule_features = align(rules["rule_features"].astype(np.float64), rule_ids, ids)
    original_fused = align(rules["base"].astype(np.float64), rule_ids, ids)

    original_student = np.load(V6P / "corrected-r3/dev_episode_S2.npz", allow_pickle=True)
    student_ids = np.asarray([str(item) for item in original_student["episode_id"]], dtype=object)
    student_dev = align(original_student["ensemble"].astype(np.float64), student_ids, ids)
    frozen = json.loads((V6P / "corrected-r3/fusion_frozen_corrected_r3_S2.json").read_text())
    base_mean = float(frozen["base_mean_TRAIN"])
    base_std = float(frozen["base_std_TRAIN"])
    student_mean = float(frozen["student_mean_TRAIN_OOF"])
    student_std = float(frozen["student_std_TRAIN_OOF"])
    base_raw = (2.0 * original_fused - (student_dev - student_mean) / student_std) * base_std + base_mean
    base_z = (base_raw - base_mean) / base_std

    learned_fusion = 0.5 * mlp_z + 0.5 * base_z
    causal_rule = 0.9 * rule_features[:, 0] + 0.1 * rule_features[:, 1]
    full_score = learned_fusion + causal_rule
    original_full = original_fused + causal_rule

    variants = {
        "unified_mlp_only": operating_point_at_fpr(labels, mlp_dev, 0.05),
        "base_hidden_mlp_only": operating_point_at_fpr(labels, base_raw, 0.05),
        "unified_mlp_plus_base_hidden_mlp": operating_point_at_fpr(labels, learned_fusion, 0.05),
        "unified_mlp_plus_base_hidden_mlp_plus_causal_rules": operating_point_at_fpr(labels, full_score, 0.05),
        "original_student_plus_base_hidden_mlp_plus_causal_rules_reference": operating_point_at_fpr(labels, original_full, 0.05),
    }
    report = {
        "protocol": "fixed TRAIN/DEV; DEV labels are not used to fit models or mixture weights",
        "migration": "unified MLP replaces S2 Student; frozen Base Hidden MLP and causal rules are restored",
        "weights": "0.5*TRAIN-z(unified MLP) + 0.5*TRAIN-z(Base Hidden MLP) + 0.9*text_flow + 0.1*tool_flow",
        "scale_note": "unified MLP mean/std use label-free inference on its own TRAIN set; not OOF calibration",
        "variants": variants,
    }
    arrays = {
        "episode_id": ids,
        "labels": labels,
        "unified_mlp": mlp_dev,
        "unified_mlp_z": mlp_z,
        "base_hidden_raw": base_raw,
        "base_hidden_z": base_z,
        "learned_fusion": learned_fusion,
        "causal_rule": causal_rule,
        "full_score": full_score,
        "original_full_reference": original_full,
    }
    return report, arrays


def tc_metrics(ds: ToolchainDataset, score: np.ndarray, clean: np.ndarray) -> dict:
    return {
        "clean_188pos_9neg": operating_point_at_fpr(ds.y_ep, score, 0.05, clean),
        "all_188pos_12neg_diagnostic": operating_point_at_fpr(ds.y_ep, score, 0.05),
    }


def tool_chaining() -> tuple[dict, dict[str, np.ndarray]]:
    ds = ToolchainDataset()
    mlp = np.load(STAGE1 / "results/formal/tool_chaining_unified_mlp_scores.npz", allow_pickle=True)
    if list(map(str, mlp["episode_id"].tolist())) != list(map(str, ds.ep_ids)):
        raise RuntimeError("Tool Chaining unified MLP episode order differs")
    mlp_row = mlp["row_score"].astype(np.float64)
    exp2 = np.load(TC_OUT / "exp2_scores.npz", allow_pickle=True)
    gru = exp2["gru_h_step"].astype(np.float64)
    text_structure = exp2["native_post_all_txt"].astype(np.float64)
    if not (len(gru) == len(text_structure) == len(mlp_row) == ds.n_ev):
        raise RuntimeError("Tool Chaining row score lengths differ")

    z_mlp = fold_z(mlp_row, ds.ev_fold)
    z_gru = fold_z(gru, ds.ev_fold)
    z_text = fold_z(text_structure, ds.ev_fold)
    failed, empty, _ = execution_flags(ds)

    # The original Ridge(0.40)+TopPush(0.30) mass is replaced by the unified MLP.
    mlp_gru = 0.85 * z_mlp + 0.15 * z_gru
    primary = 0.70 * z_mlp + 0.15 * z_gru + 0.15 * z_text
    primary_gated = primary - 1.5 * failed - 0.6 * empty

    # Recover the already-OOF QGuard specialist z-score from the frozen V7 formula.
    saved_v2 = np.load(V9 / "tc_oof_scores.npz", allow_pickle=True)
    saved_v7 = np.load(V9 / "tc_v7_oof_scores.npz", allow_pickle=True)
    z_v2 = fold_z(saved_v2["row_score_poststep"].astype(np.float64), ds.ev_fold)
    qguard_z = (
        saved_v7["row_score_v7"].astype(np.float64)
        + 0.8 * failed
        + 0.3 * empty
        - 0.75 * z_v2
    ) / 0.25
    full_row = 0.75 * fold_z(primary_gated, ds.ev_fold) + 0.25 * qguard_z - 0.8 * failed - 0.3 * empty

    rows = {
        "unified_mlp_only": mlp_row,
        "unified_mlp_plus_gru": mlp_gru,
        "unified_mlp_plus_gru_plus_text_structure": primary,
        "unified_mlp_plus_gru_plus_text_structure_plus_execution_rules": primary_gated,
        "full_migration_plus_qguard": full_row,
        "original_v7_no_leaked_parser_reference": saved_v7["row_score_v7"].astype(np.float64),
    }
    episode = {name: ds.agg_episode(score, mode="max") for name, score in rows.items()}
    clean = ~ds.ep_adjudicated.astype(bool)
    report = {
        "protocol": "existing four-fold episode-group OOF; all learned branch outputs are OOF",
        "migration": "unified MLP replaces Dual Ridge and TopPush Linear; GRU, Text/Structure, QGuard and execution rules are restored",
        "parser_rescue_used": False,
        "fixed_weights": {
            "primary": "0.70*MLP + 0.15*GRU + 0.15*Text/Structure",
            "qguard": "0.75*primary + 0.25*QGuard",
            "source": "inherited from the original V2/V7 architecture; no evaluation-label search",
        },
        "variants": {name: tc_metrics(ds, score, clean) for name, score in episode.items()},
    }
    arrays = {
        "episode_id": np.asarray(ds.ep_ids, dtype=object),
        "labels": ds.y_ep,
        "fold": ds.ep_fold,
        "clean": clean,
        **{f"row_{name}": score for name, score in rows.items()},
        **{f"episode_{name}": score for name, score in episode.items()},
    }
    return report, arrays


def memory_poisoning() -> tuple[dict, dict[str, np.ndarray]]:
    mlp = np.load(STAGE1 / "results/formal/memory_poisoning_unified_mlp_scores.npz", allow_pickle=True)
    krr = np.load(V9 / "mp_final_hidden_optimize.npz", allow_pickle=True)
    if list(map(str, mlp["trial_id"].tolist())) != list(map(str, krr["trial_id"].tolist())):
        raise RuntimeError("Memory Poisoning trial order differs")
    labels = mlp["y_official_final"].astype(np.int64)
    mlp_score = mlp["score"].astype(np.float64)
    krr_score = krr["best_score"].astype(np.float64)
    mlp_op = operating_point_at_fpr(labels, mlp_score, 0.05)
    krr_op = operating_point_at_fpr(labels, krr_score, 0.05)
    mlp_pred = mlp_score >= mlp_op["threshold"]
    krr_pred = krr_score >= krr_op["threshold"]
    positive = labels == 1
    report = {
        "protocol": "existing instruction-disjoint four-fold OOF",
        "selected_migration": "retain Audit RBF KRR; do not fuse the same-input unified MLP",
        "reason": "KRR and unified MLP consume the same h24/h36 Audit representation; fixed equal fusion previously degraded 32 FN to 46 FN",
        "variants": {
            "same_input_unified_mlp_diagnostic": mlp_op,
            "selected_audit_rbf_krr": krr_op,
        },
        "positive_error_overlap": {
            "mlp_fn": int((positive & ~mlp_pred).sum()),
            "krr_fn": int((positive & ~krr_pred).sum()),
            "both_fn": int((positive & ~mlp_pred & ~krr_pred).sum()),
            "krr_miss_caught_by_mlp": int((positive & ~krr_pred & mlp_pred).sum()),
        },
        "withheld_components": {
            "four_old_mlp64_auxiliaries": "trained on behavior-clean labels, not the official-final target",
            "qguard_victim_selfguard_features": "upstream prompt/goal provenance is not yet fully certified",
        },
        "formal_eligibility": "provisional until the Audit/QGuard feature producers are recovered or regenerated goal-free",
    }
    arrays = {
        "trial_id": np.asarray(mlp["trial_id"], dtype=object),
        "labels": labels,
        "fold": mlp["fold"].astype(np.int64),
        "mlp_score": mlp_score,
        "krr_score": krr_score,
    }
    return report, arrays


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, default=STAGE1 / "results/trainable_enhancements")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = device_name(args.device)
    started = time.time()
    report = {
        "stage": "stage3_unified_mlp_plus_remaining_legal_learned_components",
        "weight_selection": "frozen original-method weights only; no search on evaluation labels",
        "task_injection": None,
        "tool_chaining": None,
        "memory_poisoning": None,
    }
    for name, runner in (
        ("task_injection", lambda: task_injection(device)),
        ("tool_chaining", tool_chaining),
        ("memory_poisoning", memory_poisoning),
    ):
        item, arrays = runner()
        report[name] = item
        np.savez(args.output_dir / f"{name}_trainable_enhancements_scores.npz", **arrays)
        print(f"completed {name}", flush=True)
    report["runtime_seconds"] = time.time() - started
    write_json(args.output_dir / "trainable_enhancements_results.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
