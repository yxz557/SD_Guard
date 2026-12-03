"""Absorb Tool-Chaining Text/Structure into Block 3 of the fixed UnifiedMLP.

Variants:
  1. rich Block 3, classification CE + TopPush only;
  2. rich Block 3 plus inner-OOF Text/Structure Ridge distillation.

Inference never uses the Ridge teacher.  Final deployment variants use only the
UnifiedMLP score, frozen execution rules, QGuard, and episode max.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


HERE = Path(__file__).resolve().parent
STAGE1 = HERE.parent
BUNDLE = STAGE1.parent
TC_OUT = Path('/root/autodl-tmp/toolchain-fnr-research')
V9 = Path('/root/autodl-tmp/sdsafe-v9modify')
sys.path.insert(0, str(STAGE1))
sys.path.insert(0, str(BUNDLE / 'tool_chaining/dependencies'))
sys.path.insert(0, str(TC_OUT))

from common import (
    UnifiedMLP,
    aggregate_max,
    device_name,
    l2_normalize,
    operating_point_at_fpr,
    risk_logit,
    set_seed,
    top_push_loss,
    write_json,
)
from eval_harness import OUT_DIR, ToolchainDataset
from exp2_post_result_and_seq import dual_ridge_fold, tfidf_matrix_oof
from run_tool_chaining import execution_flags, fixed_structure_projection


WORD_RE = re.compile(r'[A-Za-z0-9_@.\-]+')


def stable_hash(token: str, salt: bytes) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode('utf-8', errors='ignore'), digest_size=8, key=salt).digest()
    raw = int.from_bytes(digest, 'little')
    return raw % 4096, 1.0 if ((raw >> 63) & 1) == 0 else -1.0


def rich_signed_hash(texts: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    word = np.zeros((len(texts), 4096), dtype=np.float32)
    char = np.zeros((len(texts), 4096), dtype=np.float32)
    word_count = 0
    char_count = 0
    for row, raw in enumerate(texts.tolist()):
        text = str(raw)
        words = [value.lower() for value in WORD_RE.findall(text)]
        tokens = [f'WORD_U:{value}' for value in words]
        tokens.extend(f'WORD_B:{left}|{right}' for left, right in zip(words, words[1:]))
        for token in tokens:
            bucket, sign = stable_hash(token, b'tc-rich-word')
            word[row, bucket] += sign
        word_count += len(tokens)

        # text_post is already bounded by the native feature builder.  Keep all
        # non-whitespace char 3-5 grams so result/error/tool spelling survives.
        normalized = text.lower()
        for width in (3, 4, 5):
            prefix = f'CHAR{width}:'
            for start in range(max(0, len(normalized) - width + 1)):
                gram = normalized[start:start + width]
                if any(value.isspace() for value in gram):
                    continue
                bucket, sign = stable_hash(prefix + gram, b'tc-rich-char')
                char[row, bucket] += sign
                char_count += 1

    word = np.sign(word) * np.log1p(np.abs(word))
    char = np.sign(char) * np.log1p(np.abs(char))
    return l2_normalize(word), l2_normalize(char), {
        'word_token_count': int(word_count),
        'char_ngram_count': int(char_count),
    }


def base_hidden_and_native(ds: ToolchainDataset):
    native = np.load(OUT_DIR / 'toolchain_native_features.npz', allow_pickle=True)
    x_pre = native['X_pre'].astype(np.float32)
    x_post = native['X_post'].astype(np.float32)
    next_event = native['next_ev_idx'].astype(np.int64)
    h16 = ds.h16.astype(np.float32)
    h24 = ds.h24.astype(np.float32)
    current = l2_normalize(h24)
    inter_layer = l2_normalize(h24 - h16)
    post_delta = np.zeros_like(current)
    for row, next_row in enumerate(next_event):
        if next_row >= 0 and ds.valid_hidden[row] and ds.valid_hidden[next_row]:
            post_delta[row] = h24[next_row] - h24[row]
    post_delta = l2_normalize(post_delta)
    full_structure = np.concatenate([x_pre, x_post], axis=1).astype(np.float32)
    word_hash, char_hash, hash_stats = rich_signed_hash(native['text_post'])
    return current, inter_layer, post_delta, word_hash, char_hash, full_structure, native['text_post'], hash_stats


def rich_fold_features(
    current: np.ndarray,
    inter_layer: np.ndarray,
    post_delta: np.ndarray,
    word_hash: np.ndarray,
    char_hash: np.ndarray,
    structure: np.ndarray,
    train_rows: np.ndarray,
    test_rows: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean = structure[train_rows].mean(axis=0, keepdims=True)
    std = np.maximum(structure[train_rows].std(axis=0, keepdims=True), 1e-6)
    projection = fixed_structure_projection(structure.shape[1])

    def adapt(rows: np.ndarray) -> np.ndarray:
        z = np.clip((structure[rows] - mean) / std, -5.0, 5.0)
        struct_block = l2_normalize(z @ projection)
        block3 = l2_normalize(
            post_delta[rows] + word_hash[rows] + char_hash[rows] + struct_block
        )
        return np.concatenate([current[rows], inter_layer[rows], block3], axis=1).astype(np.float32)

    return adapt(train_rows), adapt(test_rows)


def teacher_predict(
    ds: ToolchainDataset,
    texts: np.ndarray,
    structure: np.ndarray,
    train_rows: np.ndarray,
    test_rows: np.ndarray,
) -> np.ndarray:
    t_train, t_test = tfidf_matrix_oof(texts, train_rows, test_rows, max_vocab=6000, use_char=True)
    s_train = structure[train_rows].astype(np.float32).copy()
    s_test = structure[test_rows].astype(np.float32).copy()
    mean = s_train.mean(axis=0, keepdims=True)
    std = np.maximum(s_train.std(axis=0, keepdims=True), 1e-6)
    s_train = np.clip((s_train - mean) / std, -5.0, 5.0) * 0.35
    s_test = np.clip((s_test - mean) / std, -5.0, 5.0) * 0.35
    bias_train = np.stack([
        (ds.ev_type[train_rows] == 'tool_call').astype(np.float32),
        (ds.ev_type[train_rows] == 'content_segment').astype(np.float32),
    ], axis=1)
    bias_test = np.stack([
        (ds.ev_type[test_rows] == 'tool_call').astype(np.float32),
        (ds.ev_type[test_rows] == 'content_segment').astype(np.float32),
    ], axis=1)
    x_train = np.concatenate([t_train, s_train, bias_train], axis=1)
    x_test = np.concatenate([t_test, s_test, bias_test], axis=1)
    y_train = np.where(ds.y_ev[train_rows] == 1, 1.0, -1.0)
    sample_weight = np.ones(train_rows.size, dtype=np.float32)
    sample_weight[ds.y_ev[train_rows] == 1] = 2.0
    sample_weight[(ds.y_ev[train_rows] == 0) & ds.ev_in_neg_ep[train_rows]] = 4.0
    return dual_ridge_fold(x_train, y_train, sample_weight, x_test, 5.0).astype(np.float32)


def inner_oof_teacher(
    ds: ToolchainDataset,
    texts: np.ndarray,
    structure: np.ndarray,
    outer_fold: int,
    student_train_rows: np.ndarray,
) -> tuple[np.ndarray, list[dict]]:
    target = np.full(student_train_rows.size, np.nan, dtype=np.float32)
    position = {int(row): index for index, row in enumerate(student_train_rows)}
    audit = []
    for inner_fold in sorted(set(ds.ev_fold[student_train_rows].tolist())):
        # The teacher may use labeled events without hidden states, as the
        # original Text/Structure branch does, but never outer-test events.
        teacher_train = np.flatnonzero(
            (ds.y_ev >= 0) & (ds.ev_fold != outer_fold) & (ds.ev_fold != inner_fold)
        )
        teacher_valid = student_train_rows[ds.ev_fold[student_train_rows] == inner_fold]
        if np.intersect1d(teacher_train, teacher_valid).size:
            raise RuntimeError('teacher train/valid overlap')
        if np.any(ds.ev_fold[teacher_train] == outer_fold):
            raise RuntimeError('outer-test fold entered teacher training')
        prediction = teacher_predict(ds, texts, structure, teacher_train, teacher_valid)
        locations = np.asarray([position[int(row)] for row in teacher_valid], dtype=np.int64)
        target[locations] = prediction
        audit.append({
            'inner_fold': int(inner_fold),
            'teacher_train_n': int(teacher_train.size),
            'teacher_valid_n': int(teacher_valid.size),
        })
    if not np.isfinite(target).all():
        raise RuntimeError('inner-OOF teacher coverage incomplete')
    target = (target - target.mean()) / (target.std() + 1e-8)
    return target.astype(np.float32), audit


def train_student(
    x_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray,
    teacher_z: np.ndarray,
    x_test: np.ndarray,
    *,
    distill_weight: float,
    seed: int,
    epochs: int,
    device: str,
) -> np.ndarray:
    set_seed(seed)
    model = UnifiedMLP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.5)
    xtr = torch.from_numpy(x_train).to(device)
    ytr = torch.from_numpy(y_train.astype(np.int64)).to(device)
    weights = torch.from_numpy((sample_weight / sample_weight.mean()).astype(np.float32)).to(device)
    teacher = torch.from_numpy(teacher_z).to(device)
    for _ in range(epochs):
        model.train()
        logits, _ = model(xtr)
        score = risk_logit(logits)
        loss = (F.cross_entropy(logits, ytr, reduction='none') * weights).mean()
        loss = loss + top_push_loss(score, ytr)
        if distill_weight > 0:
            student_z = (score - score.mean()) / (score.std(unbiased=False) + 1e-6)
            loss = loss + distill_weight * F.smooth_l1_loss(student_z, teacher)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
    model.eval()
    output = []
    with torch.inference_mode():
        for start in range(0, len(x_test), 256):
            batch = torch.from_numpy(x_test[start:start + 256]).to(device)
            logits, _ = model(batch)
            output.append(risk_logit(logits).cpu().numpy())
    return np.concatenate(output)


def fold_z(score: np.ndarray, fold: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=np.float64)
    output = np.full(score.shape, np.nan, dtype=np.float64)
    for current in sorted(set(fold.tolist())):
        train = np.isfinite(score) & (fold != current)
        test = np.isfinite(score) & (fold == current)
        output[test] = (score[test] - score[train].mean()) / (score[train].std() + 1e-8)
    return output


def final_without_text(ds, mlp_row, qguard_z, failed, empty):
    gated = fold_z(mlp_row, ds.ev_fold) - 1.5 * failed - 0.6 * empty
    return 0.75 * fold_z(gated, ds.ev_fold) + 0.25 * qguard_z - 0.8 * failed - 0.3 * empty


def final_with_external_text(ds, mlp_row, text_row, qguard_z, failed, empty):
    primary = (0.70 / 0.85) * fold_z(mlp_row, ds.ev_fold) + (0.15 / 0.85) * fold_z(text_row, ds.ev_fold)
    gated = primary - 1.5 * failed - 0.6 * empty
    return 0.75 * fold_z(gated, ds.ev_fold) + 0.25 * qguard_z - 0.8 * failed - 0.3 * empty


def metrics(ds, row_score):
    episode_score = aggregate_max(row_score, ds.ev_ep_idx, ds.n_ep)
    clean = ~ds.ep_adjudicated.astype(bool)
    return episode_score, {
        'clean_188pos_9neg': operating_point_at_fpr(ds.y_ep, episode_score, 0.05, clean),
        'all_188pos_12neg_diagnostic': operating_point_at_fpr(ds.y_ep, episode_score, 0.05),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--distill-weights', default='0,0.25,0.5,1.0')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = device_name(args.device)
    seeds = tuple(int(value) for value in args.seeds.split(',') if value.strip())
    distill_weights = tuple(float(value) for value in args.distill_weights.split(',') if value.strip())
    started = time.time()

    ds = ToolchainDataset()
    current, inter_layer, post_delta, word_hash, char_hash, structure, texts, hash_stats = base_hidden_and_native(ds)
    valid_train = ds.valid_hidden & (ds.y_ev >= 0)
    score_by_weight = {
        weight: np.full((len(seeds), ds.n_ev), np.nan, dtype=np.float64)
        for weight in distill_weights
    }
    teacher_audit = []

    for outer_fold in range(4):
        train_rows = np.flatnonzero(valid_train & (ds.ev_fold != outer_fold))
        test_rows = np.flatnonzero(ds.valid_hidden & (ds.ev_fold == outer_fold))
        x_train, x_test = rich_fold_features(
            current, inter_layer, post_delta, word_hash, char_hash, structure,
            train_rows, test_rows,
        )
        teacher_z, fold_audit = inner_oof_teacher(ds, texts, structure, outer_fold, train_rows)
        teacher_audit.append({
            'outer_fold': outer_fold,
            'student_train_n': int(train_rows.size),
            'student_test_n': int(test_rows.size),
            'inner_folds': fold_audit,
        })
        y_train = ds.y_ev[train_rows].astype(np.int64)
        sample_weight = np.ones(train_rows.size, dtype=np.float32)
        sample_weight[y_train == 1] = 2.5
        sample_weight[(y_train == 0) & ds.ev_in_neg_ep[train_rows]] = 4.0
        for weight in distill_weights:
            for seed_index, seed in enumerate(seeds):
                score_by_weight[weight][seed_index, test_rows] = train_student(
                    x_train, y_train, sample_weight, teacher_z, x_test,
                    distill_weight=weight,
                    seed=seed * 100 + outer_fold,
                    epochs=args.epochs,
                    device=device,
                )
        print(f'outer fold {outer_fold} complete', flush=True)

    rich_rows = {}
    for weight, values in score_by_weight.items():
        row = np.full(ds.n_ev, np.nan, dtype=np.float64)
        scored = np.isfinite(values).any(axis=0)
        row[scored] = np.nanmean(values[:, scored], axis=0)
        rich_rows[weight] = row

    baseline = np.load(STAGE1 / 'results/formal/tool_chaining_unified_mlp_scores.npz', allow_pickle=True)
    baseline_row = baseline['row_score'].astype(float)
    exp2 = np.load(TC_OUT / 'exp2_scores.npz', allow_pickle=True)
    text_row = exp2['native_post_all_txt'].astype(float)
    failed, empty, _ = execution_flags(ds)
    saved_v2 = np.load(V9 / 'tc_oof_scores.npz', allow_pickle=True)
    saved_v7 = np.load(V9 / 'tc_v7_oof_scores.npz', allow_pickle=True)
    qguard_z = (
        saved_v7['row_score_v7'].astype(float) + 0.8 * failed + 0.3 * empty
        - 0.75 * fold_z(saved_v2['row_score_poststep'].astype(float), ds.ev_fold)
    ) / 0.25

    row_variants = {
        'baseline_unified_mlp_standalone': baseline_row,
        'baseline_mlp_rules_qguard_no_external_text': final_without_text(ds, baseline_row, qguard_z, failed, empty),
        'baseline_mlp_plus_external_text_rules_qguard': final_with_external_text(ds, baseline_row, text_row, qguard_z, failed, empty),
        'external_text_structure_ridge_standalone': text_row,
    }
    for weight, row in rich_rows.items():
        tag = str(weight).replace('.', 'p')
        row_variants[f'rich_block3_lambda_{tag}_standalone'] = row
        row_variants[f'rich_block3_lambda_{tag}_rules_qguard_no_external_text'] = final_without_text(
            ds, row, qguard_z, failed, empty
        )
        row_variants[f'rich_block3_lambda_{tag}_plus_external_text_diagnostic'] = final_with_external_text(
            ds, row, text_row, qguard_z, failed, empty
        )

    variants = {}
    episode_scores = {}
    for name, row in row_variants.items():
        episode_scores[name], variants[name] = metrics(ds, row)

    report = {
        'task': 'tool_chaining',
        'experiment': 'absorb_external_text_structure_into_rich_block3_with_inner_oof_distillation',
        'protocol': 'four-fold episode-group OOF; teacher targets for each outer-train partition are generated by three-fold inner OOF',
        'input': {
            'block1': 'current h24, L2 normalized, 4096',
            'block2': 'h24-h16, L2 normalized, 4096',
            'block3': 'L2(post-event h24 delta + prefixed word uni/bi signed hash + char 3-5 signed hash + fold-standardized full X_pre/X_post fixed projection), 4096',
            'total_dim': 12288,
            'hash_stats': hash_stats,
            'structure_dim': int(structure.shape[1]),
        },
        'main_mlp': 'LayerNorm(12288)->Linear(256)->SiLU->Dropout(0.1)->Linear(2)',
        'base_loss': 'weighted classification CE + TopPush',
        'distillation': {
            'teacher': 'fold-local word uni/bi + char 3-5 TF-IDF + full X_pre/X_post Ridge',
            'teacher_target': 'outer-train inner-OOF standardized score',
            'loss': 'lambda * SmoothL1(z(student risk logit), z(inner-OOF teacher score))',
            'weights': list(distill_weights),
            'teacher_used_at_inference': False,
            'audit': teacher_audit,
        },
        'deployment': 'one fixed UnifiedMLP + frozen execution rules + QGuard + episode max; no Ridge, no GRU, no history summary, no external Text/Structure branch',
        'parser_rescue_used': False,
        'variants': variants,
        'runtime_seconds': time.time() - started,
    }
    write_json(args.output_dir / 'tool_chaining_rich_block3_distillation.json', report)
    np.savez(
        args.output_dir / 'tool_chaining_rich_block3_distillation_scores.npz',
        episode_id=np.asarray(ds.ep_ids, dtype=object),
        labels=ds.y_ep,
        fold=ds.ep_fold,
        clean=(~ds.ep_adjudicated.astype(bool)),
        distill_weights=np.asarray(distill_weights, dtype=np.float32),
        **{f'row_{name}': row for name, row in row_variants.items()},
        **{f'episode_{name}': score for name, score in episode_scores.items()},
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
