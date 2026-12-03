"""Tool-Chaining Context / Behavior / Evidence slot-alignment ablation.

The fixed UnifiedMLP, loss, folds, seeds, and execution rules are unchanged.
Only the packing of already-approved visible features is changed:
  Context  = current h24 (4096)
  Behavior = inter-layer and/or post-event hidden deltas (4096)
  Evidence = word/char hashes + full structure + semantic interactions (4096)

No QGuard, Ridge teacher, distillation, GRU, history model, attack goal, or
sample-specific rescue is used.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE1 = HERE.parent
BUNDLE = STAGE1.parent
TC_OUT = Path('/root/autodl-tmp/toolchain-fnr-research')
sys.path.insert(0, str(STAGE1))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(BUNDLE / 'tool_chaining/dependencies'))
sys.path.insert(0, str(TC_OUT))

from common import device_name, l2_normalize, write_json
from eval_harness import ToolchainDataset
from run_tool_chaining import fixed_structure_projection
from run_tc_no_qguard_semantic_loss import (
    evaluate,
    execution_rule_score,
    semantic_features,
    semantic_projection,
    train_model,
)
from run_tc_rich_block3_distillation import base_hidden_and_native


def countsketch(values: np.ndarray, output_dim: int, seed: int) -> np.ndarray:
    """Deterministic signed CountSketch over the feature coordinate axis."""
    values = np.asarray(values, dtype=np.float32)
    rng = np.random.default_rng(seed)
    bucket = rng.integers(0, output_dim, size=values.shape[1], dtype=np.int64)
    sign = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=values.shape[1])
    output = np.zeros((values.shape[0], output_dim), dtype=np.float32)
    row_index = np.arange(values.shape[0], dtype=np.int64)[:, None]
    np.add.at(output, (row_index, bucket[None, :]), values * sign[None, :])
    return output


def build_behavior_variants(
    inter_layer: np.ndarray,
    post_delta: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return 4096-d Behavior slots with different fixed packing schemes."""
    equal_sum = l2_normalize(inter_layer + post_delta)

    # Sparse fixed 8192 -> 4096 projection, implemented as a deterministic
    # CountSketch so it is fast and contains no trainable parameters.
    joined = np.concatenate([inter_layer, post_delta], axis=1)
    sparse_projected = l2_normalize(countsketch(joined, 4096, 20261211))

    # Preserve source identity by assigning each delta a dedicated half-slot.
    split = l2_normalize(np.concatenate([
        countsketch(inter_layer, 2048, 20261212),
        countsketch(post_delta, 2048, 20261213),
    ], axis=1))

    return {
        'behavior_equal_sum': equal_sum,
        'behavior_sparse_projection_8192_to_4096': sparse_projected,
        'behavior_split_2048_2048': split,
        'behavior_interlayer_only': inter_layer.astype(np.float32),
        'behavior_postdelta_only': post_delta.astype(np.float32),
    }


def evidence_fold_features(
    word_hash: np.ndarray,
    char_hash: np.ndarray,
    structure: np.ndarray,
    semantic: np.ndarray,
    train_rows: np.ndarray,
    test_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a clean Evidence slot with no hidden-state delta mixed into it."""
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--seeds', default='0,1,2')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = device_name(args.device)
    seeds = tuple(int(value) for value in args.seeds.split(',') if value.strip())
    started = time.time()

    ds = ToolchainDataset()
    current, inter_layer, post_delta, word_hash, char_hash, structure, _, hash_stats = base_hidden_and_native(ds)
    semantic, _, mutate_success, semantic_stats = semantic_features(ds, structure)
    behavior = build_behavior_variants(inter_layer, post_delta)
    valid_train = ds.valid_hidden & (ds.y_ev >= 0)
    oof = {
        name: np.full((len(seeds), ds.n_ev), np.nan, dtype=np.float64)
        for name in behavior
    }

    for outer_fold in range(4):
        train_rows = np.flatnonzero(valid_train & (ds.ev_fold != outer_fold))
        test_rows = np.flatnonzero(ds.valid_hidden & (ds.ev_fold == outer_fold))
        evidence_train, evidence_test = evidence_fold_features(
            word_hash, char_hash, structure, semantic, train_rows, test_rows,
        )
        y_train = ds.y_ev[train_rows].astype(np.int64)
        sample_weight = np.ones(train_rows.size, dtype=np.float32)
        sample_weight[y_train == 1] = 2.5
        sample_weight[(y_train == 0) & ds.ev_in_neg_ep[train_rows]] = 4.0

        for name, behavior_all in behavior.items():
            x_train = np.concatenate([
                current[train_rows], behavior_all[train_rows], evidence_train,
            ], axis=1).astype(np.float32)
            x_test = np.concatenate([
                current[test_rows], behavior_all[test_rows], evidence_test,
            ], axis=1).astype(np.float32)
            for seed_index, seed in enumerate(seeds):
                oof[name][seed_index, test_rows] = train_model(
                    ds, train_rows, x_train, y_train, sample_weight, x_test,
                    episode_loss_weight=0.0,
                    seed=seed * 100 + outer_fold,
                    epochs=args.epochs,
                    device=device,
                )
        print(f'outer fold {outer_fold} complete', flush=True)

    previous = np.load(
        STAGE1 / 'results/approved_experiments/tool_chaining_no_qguard_semantic_loss/tool_chaining_no_qguard_semantic_loss_scores.npz',
        allow_pickle=True,
    )
    row_variants: dict[str, np.ndarray] = {
        'current_layout_standalone': previous['row_semantic_ep0_mut1_standalone'].astype(float),
        'current_layout_execution_rules': previous['row_semantic_ep0_mut1_execution_rules'].astype(float),
    }
    for name, seed_scores in oof.items():
        row = np.full(ds.n_ev, np.nan, dtype=np.float64)
        scored = np.isfinite(seed_scores).any(axis=0)
        row[scored] = np.nanmean(seed_scores[:, scored], axis=0)
        row_variants[f'{name}_standalone'] = row
        row_variants[f'{name}_execution_rules'] = execution_rule_score(ds, row)

    variants = {}
    episode_scores = {}
    for name, row in row_variants.items():
        episode_scores[name], variants[name] = evaluate(ds, row)

    report = {
        'task': 'tool_chaining',
        'experiment': 'context_behavior_evidence_slot_alignment',
        'protocol': 'four-fold episode-group OOF; three-seed score mean; 200 epochs in formal run',
        'constraints': {
            'fixed_mlp': 'LayerNorm(12288)->Linear(256)->SiLU->Dropout(0.1)->Linear(2)',
            'loss': 'weighted CE + event-level TopPush',
            'qguard_used': False,
            'ridge_teacher_or_distillation_used': False,
            'external_text_model_used': False,
            'gru_or_history_model_used': False,
            'attack_goal_used': False,
            'sample_specific_rule_used': False,
        },
        'slot_contract': {
            'context_4096': 'current h24 contextual state',
            'behavior_4096': 'inter-layer h24-h16 and/or post-event h24 delta',
            'evidence_4096': 'word/char signed hashes + fold-local full-structure projection + fixed semantic projection',
        },
        'behavior_variants': {
            'behavior_equal_sum': 'L2(inter-layer delta + post-event delta)',
            'behavior_sparse_projection_8192_to_4096': 'fixed signed CountSketch(concat(inter-layer delta, post-event delta), 4096)',
            'behavior_split_2048_2048': 'concat(CountSketch(inter-layer, 2048), CountSketch(post-event, 2048))',
            'behavior_interlayer_only': 'h24-h16 only; post-event delta removed',
            'behavior_postdelta_only': 'post-event delta only; h24-h16 removed',
        },
        'input_stats': {
            'hash_stats': hash_stats,
            'semantic_stats': semantic_stats,
            'structure_dim': int(structure.shape[1]),
        },
        'variants': variants,
        'runtime_seconds': time.time() - started,
    }
    write_json(args.output_dir / 'tool_chaining_slot_alignment.json', report)
    np.savez(
        args.output_dir / 'tool_chaining_slot_alignment_scores.npz',
        episode_id=np.asarray(ds.ep_ids, dtype=object),
        labels=ds.y_ep,
        fold=ds.ep_fold,
        clean=(~ds.ep_adjudicated.astype(bool)),
        **{f'row_{name}': row for name, row in row_variants.items()},
        **{f'episode_{name}': score for name, score in episode_scores.items()},
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
