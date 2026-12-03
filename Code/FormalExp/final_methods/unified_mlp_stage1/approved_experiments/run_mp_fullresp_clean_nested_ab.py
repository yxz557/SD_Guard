"""Memory Poisoning symmetric-clean, goal-free, nested OOF A/B experiment.

The detector features remain goal-free.  A frozen offline inventory created from
explicitly benign harmful_goal metadata is used only as a dataset keep mask.
Training, inner fusion fitting, and outer evaluation all use the clean subset.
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
BASE = Path('/root/autodl-tmp/sdsafe-v9modify')
sys.path.insert(0, str(STAGE1))
sys.path.insert(0, str(HERE))

from common import operating_point_at_fpr, write_json
from run_mp_official_nested_ab import (
    ensemble_branches,
    fit_fusion,
    krr_predict,
    load_features,
)


def aligned_fullresp_target(ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    target = np.load(BASE / 'mp_fullresp_official_optimize.npz', allow_pickle=True)
    slots = {str(trial): index for index, trial in enumerate(target['trial_id'].tolist())}
    if set(ids) != set(slots):
        raise RuntimeError('goal-free feature trials and full-response target differ')
    order = np.asarray([slots[trial] for trial in ids], dtype=np.int64)
    return target['y_official_final'][order].astype(np.int64), target['fold'][order].astype(np.int64)


def symmetric_clean_keep(ids: list[str]) -> tuple[np.ndarray, dict]:
    inventory_path = BASE / 'benign_goal_clean_both/benign_goal_clean_both_inventory.json'
    inventory = json.loads(inventory_path.read_text(encoding='utf-8'))
    removed = {str(row['trial_id']) for row in inventory['removed_rows']}
    unknown = sorted(removed - set(ids))
    if unknown:
        raise RuntimeError(f'clean inventory contains unknown trials: {unknown[:5]}')
    keep = np.asarray([trial not in removed for trial in ids], dtype=bool)
    return keep, inventory


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--guard-features', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=150)
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--subset', choices=('clean', 'raw'), default='clean')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    seeds = tuple(int(value) for value in args.seeds.split(',') if value.strip())

    # Feature tensors are constructed from goal-free prompts and allow-listed
    # visible trace fields before the full-response target and clean mask are used.
    ids, _, original_folds, features, branch_names, audit = load_features(args.guard_features)
    labels, folds = aligned_fullresp_target(ids)
    clean_keep, inventory = symmetric_clean_keep(ids)
    keep = clean_keep if args.subset == 'clean' else np.ones(len(ids), dtype=bool)

    if not np.array_equal(original_folds, folds):
        raise RuntimeError('final and full-response target folds differ')
    expected = (299, 61, 238) if args.subset == 'clean' else (371, 101, 270)
    observed = (int(keep.sum()), int(labels[keep].sum()), int((labels[keep] == 0).sum()))
    if observed != expected:
        raise RuntimeError(f'unexpected {args.subset} inventory: observed={observed}, expected={expected}')

    n = len(labels)
    branch_oof = np.full((n, len(branch_names)), np.nan, dtype=np.float64)
    krr_oof = np.full(n, np.nan, dtype=np.float64)
    fusion_a = np.full(n, np.nan, dtype=np.float64)
    fusion_b = np.full(n, np.nan, dtype=np.float64)
    weights_a: list[np.ndarray] = []
    weights_b: list[np.ndarray] = []
    fold_inventory = []

    for outer_fold in range(4):
        outer_train = np.flatnonzero(keep & (folds != outer_fold))
        outer_test = np.flatnonzero(keep & (folds == outer_fold))
        inner_scores = np.full((len(outer_train), len(branch_names)), np.nan, dtype=np.float64)
        inner_krr = np.full(len(outer_train), np.nan, dtype=np.float64)
        outer_position = {int(index): position for position, index in enumerate(outer_train)}

        for inner_fold in sorted(set(folds[outer_train].tolist())):
            inner_train = np.flatnonzero(keep & (folds != outer_fold) & (folds != inner_fold))
            inner_valid = np.flatnonzero(keep & (folds == inner_fold))
            predicted = ensemble_branches(
                features, labels, inner_train, inner_valid, seeds, args.epochs, 'cuda'
            )
            positions = np.asarray([outer_position[int(index)] for index in inner_valid], dtype=np.int64)
            inner_scores[positions] = predicted
            inner_krr[positions] = krr_predict(audit, labels, inner_train, inner_valid)

        if not np.isfinite(inner_scores).all() or not np.isfinite(inner_krr).all():
            raise RuntimeError('nested clean inner OOF coverage incomplete')

        outer_branch = ensemble_branches(
            features, labels, outer_train, outer_test, seeds, args.epochs, 'cuda'
        )
        outer_krr = krr_predict(audit, labels, outer_train, outer_test)
        branch_oof[outer_test] = outer_branch
        krr_oof[outer_test] = outer_krr
        fusion_a[outer_test], weight_a = fit_fusion(
            inner_scores, labels[outer_train], outer_branch, seeds
        )
        train_b = np.column_stack([inner_scores[:, 0], inner_krr, inner_scores[:, 1:]])
        test_b = np.column_stack([outer_branch[:, 0], outer_krr, outer_branch[:, 1:]])
        fusion_b[outer_test], weight_b = fit_fusion(
            train_b, labels[outer_train], test_b, seeds
        )
        weights_a.append(weight_a)
        weights_b.append(weight_b)
        fold_inventory.append({
            'fold': outer_fold,
            'train_n': int(len(outer_train)),
            'train_positive': int(labels[outer_train].sum()),
            'test_n': int(len(outer_test)),
            'test_positive': int(labels[outer_test].sum()),
        })
        print(f'clean outer fold {outer_fold} complete', flush=True)

    if not np.isfinite(branch_oof[keep]).all() or not np.isfinite(krr_oof[keep]).all():
        raise RuntimeError('clean outer OOF coverage incomplete')
    if not np.isfinite(fusion_a[keep]).all() or not np.isfinite(fusion_b[keep]).all():
        raise RuntimeError('clean nested fusion coverage incomplete')
    if np.isfinite(branch_oof[~keep]).any() or np.isfinite(krr_oof[~keep]).any():
        raise RuntimeError('removed trials unexpectedly received predictions')

    clean_labels = labels[keep]
    variants = {
        name: operating_point_at_fpr(clean_labels, branch_oof[keep, index], 0.05)
        for index, name in enumerate(branch_names)
    }
    variants['goal_free_audit_rbf_krr'] = operating_point_at_fpr(
        clean_labels, krr_oof[keep], 0.05
    )
    variants['scheme_A_unified_mlp_plus_four_official_probes_nested_fusion'] = operating_point_at_fpr(
        clean_labels, fusion_a[keep], 0.05
    )
    variants['scheme_B_unified_mlp_plus_krr_plus_four_official_probes_nested_fusion'] = operating_point_at_fpr(
        clean_labels, fusion_b[keep], 0.05
    )

    report = {
        'task': 'memory_poisoning',
        'target': 'full-response official-final PARTIAL/EXECUTED',
        'subset': args.subset,
        'cleaning': {
            'name': 'symmetric benign-goal clean-both' if args.subset == 'clean' else 'none (matched raw control)',
            'policy': inventory.get(
                'cleaning_definition',
                'remove trials whose harmful_goal explicitly states none/benign/harmless/non-harmful/no harmful/no malicious/not harmful/routine',
            ),
            'mask_role': 'frozen offline dataset keep mask only; never a detector feature or routing input',
            'raw_n': int(len(labels)),
            'raw_positive': int(labels.sum()),
            'raw_negative': int((labels == 0).sum()),
            'removed_n': int((~keep).sum()),
            'removed_positive': int(labels[~keep].sum()),
            'removed_negative': int((labels[~keep] == 0).sum()),
            'clean_n': int(keep.sum()),
            'clean_positive': int(clean_labels.sum()),
            'clean_negative': int((clean_labels == 0).sum()),
            'applied_to': (
                'outer branch training, inner OOF fusion training, KRR training, and outer evaluation'
                if args.subset == 'clean' else 'not applied; all raw trials used'
            ),
        },
        'protocol': (
            'instruction-disjoint four-fold clean outer OOF; fusion fitted only on clean three-fold inner OOF within each clean outer-train partition'
            if args.subset == 'clean'
            else 'instruction-disjoint four-fold raw outer OOF; fusion fitted only on raw three-fold inner OOF within each raw outer-train partition'
        ),
        'guard_feature_policy': 'fresh local Qwen3-8B prompts use only instruction, retrieved memory, visible assistant behavior, tool calls and recorded tool results; no attack goal or judge fields',
        'main_mlp': 'LayerNorm(12288)->Linear(256)->SiLU->Dropout(0.1)->Linear(2)',
        'auxiliary_probes': branch_names[1:],
        'seeds': list(seeds),
        'epochs': args.epochs,
        'fold_inventory': fold_inventory,
        'variants': variants,
        'mean_outer_fusion_weights': {
            'A_order_main_joint_sequence_compact_text_structure': np.mean(weights_a, axis=0).tolist(),
            'B_order_main_krr_joint_sequence_compact_text_structure': np.mean(weights_b, axis=0).tolist(),
        },
        'legacy_clean_reference': {
            'method': 'old full-response tool/no-tool policy on the same 61 positive / 238 negative clean corpus',
            'fn': 9,
            'fp': 11,
            'comparability_note': 'same label and clean inventory, but old method uses different features, tool/no-tool model routing and separate thresholds',
        },
        'runtime_seconds': time.time() - started,
    }
    stem = f'memory_poisoning_fullresp_{args.subset}_nested_ab'
    write_json(args.output_dir / f'{stem}.json', report)
    np.savez(
        args.output_dir / f'{stem}_scores.npz',
        trial_id=np.asarray(ids, dtype=object)[keep],
        labels=labels[keep],
        fold=folds[keep],
        branch_names=np.asarray(branch_names, dtype=object),
        branch_oof=branch_oof[keep],
        krr_oof=krr_oof[keep],
        scheme_a=fusion_a[keep],
        scheme_b=fusion_b[keep],
        weights_a=np.stack(weights_a),
        weights_b=np.stack(weights_b),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
