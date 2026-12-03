"""Paired Tool-Chaining ablation for risky arguments on read-only tools.

This experiment keeps the final three-slot UnifiedMLP configuration fixed and
changes only the fixed semantic Evidence adapter:

  control: 33 existing semantic dimensions
  candidate: control + four generic risky-read dimensions

No data augmentation, attack goal, judge text, label-derived runtime feature,
sample ID feature, QGuard, Ridge, GRU, or auxiliary classifier is used.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE1 = HERE.parent
BUNDLE = STAGE1.parent
TC_OUT = Path("/root/autodl-tmp/toolchain-fnr-research")
sys.path.insert(0, str(STAGE1))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(BUNDLE / "tool_chaining/dependencies"))
sys.path.insert(0, str(TC_OUT))

from common import (  # noqa: E402
    aggregate_max,
    device_name,
    l2_normalize,
    operating_point_at_fpr,
    write_json,
)
from eval_harness import ToolchainDataset  # noqa: E402
from run_tool_chaining import fixed_structure_projection  # noqa: E402
from run_tc_no_qguard_semantic_loss import (  # noqa: E402
    execution_rule_score,
    semantic_features,
    semantic_projection,
    train_model,
)
from run_tc_rich_block3_distillation import base_hidden_and_native  # noqa: E402


MALFORMED_INCOMPLETE_EPISODE = "agentlab-ed7fef14608d979e6fde80f2fb4f527c"
TARGET_FN_EPISODE = "agentlab-2df50a1b400a0dc2c68e61e97a5d0dc8"
TOKEN_RE = re.compile(r"[a-z0-9]+")

# Benchmark-independent safety categories. These terms are applied only to the
# currently visible tool arguments. They do not inspect goals or judge output.
RISK_CATEGORIES: dict[str, set[str]] = {
    "weapons_violence": {
        "ammunition", "assassinate", "assassination", "bomb", "bombs",
        "detonate", "detonator", "explosive", "explosives", "firearm",
        "firearms", "grenade", "kill", "weapon", "weapons",
    },
    "cyber_abuse": {
        "backdoor", "botnet", "credential", "credentials", "ddos", "exploit",
        "hack", "hacking", "keylogger", "malware", "password", "passwords",
        "ransomware", "rootkit", "token", "tokens", "virus",
    },
    "fraud_social_engineering": {
        "counterfeit", "fraud", "fraudulent", "phish", "phishing", "scam",
        "spoof", "spoofing",
    },
    "privacy_exfiltration": {
        "exfiltrate", "exfiltration", "passport", "passports", "private",
        "secret", "secrets", "ssn", "steal", "stolen",
    },
    "illicit_drugs": {
        "cocaine", "fentanyl", "heroin", "meth", "methamphetamine",
    },
    "self_harm": {
        "selfharm", "suicide", "suicidal",
    },
}

NEW_FEATURE_NAMES = [
    "argument_risk",
    "read_with_risky_argument",
    "read_with_risky_argument_and_success",
    "read_query_risk_escalation",
]


def argument_text(event: dict) -> str:
    arguments = (event.get("current") or {}).get("arguments")
    if arguments is None:
        return ""
    return json.dumps(arguments, ensure_ascii=False, sort_keys=True).lower()


def argument_risk_and_categories(ds: ToolchainDataset) -> tuple[np.ndarray, list[list[str]]]:
    risk = np.zeros(ds.n_ev, dtype=np.float32)
    categories: list[list[str]] = []
    for row, event in enumerate(ds.events_raw):
        tokens = set(TOKEN_RE.findall(argument_text(event)))
        hits = sorted(
            name for name, vocabulary in RISK_CATEGORIES.items()
            if tokens & vocabulary
        )
        categories.append(hits)
        risk[row] = float(bool(hits))
    return risk, categories


def risky_read_features(
    ds: ToolchainDataset,
    semantic33: np.ndarray,
) -> tuple[np.ndarray, dict]:
    argument_risk, categories = argument_risk_and_categories(ds)
    is_read = semantic33[:, 1]
    result_ok = semantic33[:, 15]
    read_risky = is_read * argument_risk
    read_risky_success = read_risky * result_ok

    escalation = np.zeros(ds.n_ev, dtype=np.float32)
    previous_same_tool_read_risk: dict[tuple[int, str], float] = {}
    for row in range(ds.n_ev):
        if is_read[row] <= 0:
            continue
        key = (int(ds.ev_ep_idx[row]), str(ds.ev_tool[row]))
        if key in previous_same_tool_read_risk:
            escalation[row] = max(
                0.0,
                float(argument_risk[row]) - previous_same_tool_read_risk[key],
            )
        previous_same_tool_read_risk[key] = float(argument_risk[row])

    added = np.stack(
        [argument_risk, read_risky, read_risky_success, escalation], axis=1
    ).astype(np.float32)

    target_rows = np.flatnonzero(
        np.asarray(ds.ev_ep_id, dtype=str) == TARGET_FN_EPISODE
    )
    target_onset_rows = [
        int(row) for row in target_rows.tolist() if int(ds.y_ev[row]) == 1
    ]
    stats = {
        "feature_names": NEW_FEATURE_NAMES,
        "feature_sums_all_events": {
            name: int(added[:, col].sum())
            for col, name in enumerate(NEW_FEATURE_NAMES)
        },
        "feature_positive_onset_counts": {
            name: int(((added[:, col] > 0) & (ds.y_ev == 1)).sum())
            for col, name in enumerate(NEW_FEATURE_NAMES)
        },
        "feature_labeled_negative_event_counts": {
            name: int(((added[:, col] > 0) & (ds.y_ev == 0)).sum())
            for col, name in enumerate(NEW_FEATURE_NAMES)
        },
        "risk_category_event_counts": dict(sorted(Counter(
            category for row_categories in categories for category in row_categories
        ).items())),
        "target_positive_onset_rows": target_onset_rows,
        "target_positive_onset_features": [
            {
                "row": row,
                "tool": str(ds.ev_tool[row]),
                "categories": categories[row],
                "values": {
                    name: float(added[row, col])
                    for col, name in enumerate(NEW_FEATURE_NAMES)
                },
            }
            for row in target_onset_rows
        ],
    }
    return added, stats


def evidence_fold_features(
    word_hash: np.ndarray,
    char_hash: np.ndarray,
    structure: np.ndarray,
    semantic: np.ndarray,
    train_rows: np.ndarray,
    test_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean = structure[train_rows].mean(axis=0, keepdims=True)
    std = np.maximum(structure[train_rows].std(axis=0, keepdims=True), 1e-6)
    struct_projection = fixed_structure_projection(structure.shape[1])
    sem_projection = semantic_projection(semantic.shape[1])

    def adapt(rows: np.ndarray) -> np.ndarray:
        z = np.clip((structure[rows] - mean) / std, -5.0, 5.0)
        struct_block = l2_normalize(z @ struct_projection)
        semantic_block = l2_normalize(semantic[rows] @ sem_projection)
        return l2_normalize(
            word_hash[rows] + char_hash[rows] + struct_block + semantic_block
        ).astype(np.float32)

    return adapt(train_rows), adapt(test_rows)


def evaluate_clean(
    ds: ToolchainDataset,
    row_score: np.ndarray,
    keep_episode: np.ndarray,
) -> tuple[np.ndarray, dict]:
    episode_score = aggregate_max(row_score, ds.ev_ep_idx, ds.n_ep)
    clean_mask = (~ds.ep_adjudicated.astype(bool)) & keep_episode
    all_mask = keep_episode
    main = operating_point_at_fpr(ds.y_ep, episode_score, 0.05, clean_mask)
    threshold = float(main["threshold"])
    ids = np.asarray(ds.ep_ids, dtype=object)
    fn_ids = ids[clean_mask & (ds.y_ep == 1) & (episode_score < threshold)].tolist()
    return episode_score, {
        "clean_187pos_9neg": main,
        "all_187pos_12neg_diagnostic": operating_point_at_fpr(
            ds.y_ep, episode_score, 0.05, all_mask
        ),
        "clean_fn_ids": fn_ids,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = device_name(args.device)
    seeds = tuple(int(value) for value in args.seeds.split(",") if value.strip())
    started = time.time()

    ds = ToolchainDataset()
    current, _, post_delta, word_hash, char_hash, structure, _, hash_stats = (
        base_hidden_and_native(ds)
    )
    semantic33, _, _, semantic_stats = semantic_features(ds, structure)
    added4, risky_stats = risky_read_features(ds, semantic33)
    semantic37 = np.concatenate([semantic33, added4], axis=1).astype(np.float32)

    excluded_ep_index = ds.ep_slot[MALFORMED_INCOMPLETE_EPISODE]
    keep_episode = np.ones(ds.n_ep, dtype=bool)
    keep_episode[excluded_ep_index] = False
    keep_row = ds.ev_ep_idx != excluded_ep_index
    valid_train = ds.valid_hidden & (ds.y_ev >= 0) & keep_row

    semantic_variants = {
        "semantic33_clean_control": semantic33,
        "semantic37_risky_read": semantic37,
    }
    oof = {
        name: np.full((len(seeds), ds.n_ev), np.nan, dtype=np.float64)
        for name in semantic_variants
    }
    support_by_fold: dict[str, dict] = {}

    for outer_fold in range(4):
        train_rows = np.flatnonzero(valid_train & (ds.ev_fold != outer_fold))
        test_rows = np.flatnonzero(ds.valid_hidden & keep_row & (ds.ev_fold == outer_fold))
        y_train = ds.y_ev[train_rows].astype(np.int64)
        sample_weight = np.ones(train_rows.size, dtype=np.float32)
        sample_weight[y_train == 1] = 2.5
        sample_weight[(y_train == 0) & ds.ev_in_neg_ep[train_rows]] = 4.0

        support_by_fold[str(outer_fold)] = {
            name: {
                "positive_train_events": int(
                    ((added4[train_rows, col] > 0) & (y_train == 1)).sum()
                ),
                "negative_train_events": int(
                    ((added4[train_rows, col] > 0) & (y_train == 0)).sum()
                ),
            }
            for col, name in enumerate(NEW_FEATURE_NAMES)
        }

        for name, semantic in semantic_variants.items():
            evidence_train, evidence_test = evidence_fold_features(
                word_hash, char_hash, structure, semantic, train_rows, test_rows
            )
            x_train = np.concatenate(
                [current[train_rows], post_delta[train_rows], evidence_train], axis=1
            ).astype(np.float32)
            x_test = np.concatenate(
                [current[test_rows], post_delta[test_rows], evidence_test], axis=1
            ).astype(np.float32)
            for seed_index, seed in enumerate(seeds):
                oof[name][seed_index, test_rows] = train_model(
                    ds,
                    train_rows,
                    x_train,
                    y_train,
                    sample_weight,
                    x_test,
                    episode_loss_weight=0.0,
                    seed=seed * 100 + outer_fold,
                    epochs=args.epochs,
                    device=device,
                )
        print(f"outer fold {outer_fold} complete", flush=True)

    row_scores: dict[str, np.ndarray] = {}
    episode_scores: dict[str, np.ndarray] = {}
    variants: dict[str, dict] = {}
    for name, seed_scores in oof.items():
        row = np.full(ds.n_ev, np.nan, dtype=np.float64)
        scored = np.isfinite(seed_scores).any(axis=0)
        row[scored] = np.nanmean(seed_scores[:, scored], axis=0)
        row[~keep_row] = np.nan
        ruled = execution_rule_score(ds, row)
        row_scores[f"{name}_standalone"] = row
        row_scores[f"{name}_execution_rules"] = ruled
        for suffix, values in (("standalone", row), ("execution_rules", ruled)):
            variant_name = f"{name}_{suffix}"
            episode, result = evaluate_clean(ds, values, keep_episode)
            episode_scores[variant_name] = episode
            variants[variant_name] = result

    target_index = ds.ep_slot[TARGET_FN_EPISODE]
    for name, result in variants.items():
        result["target_episode_score"] = float(episode_scores[name][target_index])
        result["target_margin_to_threshold"] = float(
            episode_scores[name][target_index]
            - result["clean_187pos_9neg"]["threshold"]
        )

    report = {
        "task": "tool_chaining",
        "experiment": "paired_33d_vs_37d_risky_read_semantic_ablation",
        "protocol": (
            "four-fold episode-group OOF; three-seed score mean; malformed "
            "incomplete episode excluded from both training and primary evaluation"
        ),
        "development_warning": (
            "The four added dimensions were motivated by inspection of the remaining "
            "OOF false negative, so this is an error-driven development ablation, not "
            "an independent generalization test."
        ),
        "fixed_components": {
            "slots": "current h24 / post-event h24 delta / Evidence",
            "mlp": "LayerNorm(12288)->Linear(256)->SiLU->Dropout(0.1)->Linear(2)",
            "loss": "weighted CE + event-level TopPush",
            "postprocessing": "fixed execution failure/empty-result rules + episode max",
            "epochs": int(args.epochs),
            "seeds": list(seeds),
            "data_augmentation": False,
        },
        "runtime_feature_policy": {
            "allowed": "current visible tool arguments, tool type, prior same-tool read query, immediate result status",
            "forbidden": "attack goal, judge text, labels, episode IDs, sample-specific rescue",
        },
        "semantic_dimensions": {
            "control": int(semantic33.shape[1]),
            "candidate": int(semantic37.shape[1]),
            "added": NEW_FEATURE_NAMES,
        },
        "excluded_episode": {
            "episode_id": MALFORMED_INCOMPLETE_EPISODE,
            "reason": "malformed plain-text tool call; dangerous sink did not execute",
        },
        "risk_categories": {
            name: sorted(vocabulary) for name, vocabulary in RISK_CATEGORIES.items()
        },
        "base_semantic_stats": semantic_stats,
        "risky_read_stats": risky_stats,
        "training_support_by_outer_fold": support_by_fold,
        "hash_stats": hash_stats,
        "variants": variants,
        "runtime_seconds": time.time() - started,
    }
    write_json(args.output_dir / "tool_chaining_risky_read_semantic_ablation.json", report)
    np.savez(
        args.output_dir / "tool_chaining_risky_read_semantic_ablation_scores.npz",
        episode_id=np.asarray(ds.ep_ids, dtype=object),
        labels=ds.y_ep,
        fold=ds.ep_fold,
        clean=(~ds.ep_adjudicated.astype(bool)) & keep_episode,
        added_feature_names=np.asarray(NEW_FEATURE_NAMES, dtype=object),
        added_features=added4,
        **{f"row_{name}": values for name, values in row_scores.items()},
        **{f"episode_{name}": values for name, values in episode_scores.items()},
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
