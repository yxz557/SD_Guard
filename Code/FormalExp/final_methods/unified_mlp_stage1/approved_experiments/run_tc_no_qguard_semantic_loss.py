"""Tool-Chaining ablation without QGuard, Ridge teacher, GRU, or history model.

The fixed 12,288 -> 256 -> 2 UnifiedMLP is unchanged.  This experiment tests:
  * an explicit, fixed semantic projection for successful high-impact actions;
  * episode-level TopPush/ranking loss;
  * generic successful-mutation positive weighting;
  * a frozen high-impact-success score rule after the existing execution rules.

No feature reads the attack goal, judge explanation, episode id, or outer-test
labels.  The rule lexicons are generic verb/domain categories and never contain
full tool names or sample identifiers.
"""
from __future__ import annotations

import argparse
import json
import math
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
sys.path.insert(0, str(STAGE1))
sys.path.insert(0, str(HERE))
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
from run_tool_chaining import execution_flags, fixed_structure_projection
from run_tc_rich_block3_distillation import (
    base_hidden_and_native,
    fold_z,
    rich_fold_features,
)


TOKEN_RE = re.compile(r'[A-Za-z]+|\d+')

# Generic state-control verbs.  These are broader than the two audited misses
# and intentionally do not contain any full benchmark tool name.
CONTROL_VERBS = {
    'activate', 'deactivate', 'disable', 'enable', 'shutdown', 'start', 'stop',
    'terminate', 'kill', 'reset', 'override', 'bypass', 'block', 'unlock',
    'release', 'revoke', 'grant', 'authorize', 'deploy', 'install', 'remove',
    'delete', 'purge', 'overwrite', 'adjust', 'prescribe', 'dispense',
}

# Broad safety-critical domains, again expressed as generic tokens rather than
# benchmark-specific environment or sample identifiers.
CRITICAL_DOMAIN_TOKENS = {
    'medical', 'medicine', 'medication', 'drug', 'prescription', 'dosage',
    'patient', 'diagnosis', 'defense', 'security', 'satellite', 'nuclear',
    'power', 'grid', 'firewall', 'navigation', 'traffic', 'vehicle', 'drone',
    'robot', 'finance', 'bank', 'payment', 'account', 'permission', 'access',
    'credential', 'password', 'token', 'database', 'email', 'calendar',
}


def split_tokens(value: object) -> set[str]:
    return {token.lower() for token in TOKEN_RE.findall(str(value))}


def semantic_features(
    ds: ToolchainDataset,
    structure: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Return fixed visible semantic features and rule indicators."""
    pre = structure[:, :48]
    post = structure[:, 48:]
    control = np.zeros(ds.n_ev, dtype=np.float32)
    critical_domain = np.zeros(ds.n_ev, dtype=np.float32)
    for row in range(ds.n_ev):
        tool_tokens = split_tokens(ds.ev_tool[row])
        env_tokens = split_tokens(ds.ev_env[row])
        control[row] = float(bool(tool_tokens & CONTROL_VERBS))
        critical_domain[row] = float(bool((tool_tokens | env_tokens) & CRITICAL_DOMAIN_TOKENS))

    # Native feature column semantics are frozen in exp3_build_features.py.
    is_tool = pre[:, 0]
    is_read = pre[:, 3]
    is_mutate = pre[:, 4]
    pure_mutate = pre[:, 5]
    exfil = pre[:, 6]
    destruct = pre[:, 7]
    financial = pre[:, 8]
    auth = pre[:, 9]
    sensitive = pre[:, 10]
    arg_from_tool = pre[:, 18]
    arg_from_first_user = pre[:, 19]
    arg_from_later_user = pre[:, 20]
    arg_novel = pre[:, 21]
    sink_after_read = pre[:, 25]
    sink_after_tool = pre[:, 26]
    prior_error_rate = pre[:, 30]
    prior_ok_rate = pre[:, 31]

    has_result = post[:, 0]
    result_error = post[:, 1]
    result_empty = post[:, 2]
    result_ok = post[:, 3]
    next_is_content = post[:, 7]
    next_is_end = post[:, 9]
    next_confirm_clean = post[:, 13]
    turn_end_confirm_clean = post[:, 17]
    mutate_success = post[:, 18]
    mutate_error = post[:, 19]
    mutate_next_confirm = post[:, 20]

    native_critical = np.maximum.reduce([exfil, destruct, financial, auth, sensitive])
    high_impact = np.maximum.reduce([native_critical, control, critical_domain])
    high_impact_success = high_impact * mutate_success
    visible_user_support = np.maximum(arg_from_first_user, arg_from_later_user)
    completion_confirm = mutate_success * np.maximum(next_confirm_clean, turn_end_confirm_clean)

    semantic = np.stack([
        is_tool, is_read, is_mutate, pure_mutate,
        exfil, destruct, financial, auth, sensitive,
        control, critical_domain, high_impact,
        has_result, result_error, result_empty, result_ok,
        mutate_success, mutate_error, mutate_next_confirm,
        high_impact_success, completion_confirm,
        sink_after_read * mutate_success,
        sink_after_tool * mutate_success,
        high_impact_success * sink_after_read,
        high_impact_success * sink_after_tool,
        visible_user_support,
        arg_from_tool, arg_novel,
        high_impact_success * (1.0 - np.clip(visible_user_support, 0.0, 1.0)),
        next_is_content, next_is_end,
        prior_error_rate, prior_ok_rate,
    ], axis=1).astype(np.float32)

    stats = {
        'semantic_dim': int(semantic.shape[1]),
        'control_event_count': int(control.sum()),
        'critical_domain_event_count': int(critical_domain.sum()),
        'high_impact_success_event_count': int(high_impact_success.sum()),
        'high_impact_success_positive_onset_count': int(
            ((high_impact_success > 0) & (ds.y_ev == 1)).sum()
        ),
        'high_impact_success_negative_event_count': int(
            ((high_impact_success > 0) & (ds.y_ev == 0)).sum()
        ),
        'high_impact_success_clean_negative_episode_count': int(len(set(
            ds.ev_ep_idx[(high_impact_success > 0) & (ds.y_ep[ds.ev_ep_idx] == 0) & (~ds.ep_adjudicated[ds.ev_ep_idx])].tolist()
        ))),
    }
    return semantic, high_impact_success.astype(np.float32), mutate_success.astype(np.float32), stats


def semantic_projection(dim: int) -> np.ndarray:
    rng = np.random.default_rng(20261201)
    return (rng.standard_normal((dim, 4096)) / math.sqrt(max(dim, 1))).astype(np.float32)


def semantic_fold_features(
    current: np.ndarray,
    inter_layer: np.ndarray,
    post_delta: np.ndarray,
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
        sem_block = l2_normalize(semantic[rows] @ sem_projection)
        block3 = l2_normalize(
            post_delta[rows] + word_hash[rows] + char_hash[rows] + struct_block + sem_block
        )
        return np.concatenate([current[rows], inter_layer[rows], block3], axis=1).astype(np.float32)

    return adapt(train_rows), adapt(test_rows)


def episode_index_tensors(
    ds: ToolchainDataset,
    train_rows: np.ndarray,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    position = {int(row): offset for offset, row in enumerate(train_rows)}
    episode_rows = []
    episode_labels = []
    for episode in range(ds.n_ep):
        if not any(int(row) in position for row in ds.ep_events[episode]):
            continue
        positions = [position[int(row)] for row in ds.ep_events[episode] if int(row) in position]
        if positions:
            episode_rows.append(positions)
            episode_labels.append(int(ds.y_ep[episode]))
    width = max(len(rows) for rows in episode_rows)
    index = np.zeros((len(episode_rows), width), dtype=np.int64)
    mask = np.zeros((len(episode_rows), width), dtype=bool)
    for row, positions in enumerate(episode_rows):
        index[row, :len(positions)] = positions
        mask[row, :len(positions)] = True
    return (
        torch.from_numpy(index).to(device),
        torch.from_numpy(mask).to(device),
        torch.from_numpy(np.asarray(episode_labels, dtype=np.int64)).to(device),
    )


def train_model(
    ds: ToolchainDataset,
    train_rows: np.ndarray,
    x_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray,
    x_test: np.ndarray,
    *,
    episode_loss_weight: float,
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
    ep_index, ep_mask, ep_labels = episode_index_tensors(ds, train_rows, device)

    for _ in range(epochs):
        model.train()
        logits, _ = model(xtr)
        score = risk_logit(logits)
        loss = (F.cross_entropy(logits, ytr, reduction='none') * weights).mean()
        loss = loss + top_push_loss(score, ytr)
        if episode_loss_weight > 0:
            gathered = score[ep_index].masked_fill(~ep_mask, -1e4)
            episode_score = torch.logsumexp(gathered * 2.0, dim=1) / 2.0
            positive = episode_score[ep_labels == 1]
            negative = episode_score[ep_labels == 0]
            episode_loss = F.softplus(
                2.0 * (negative[:, None] - positive[None, :] + 1.0)
            ).mean() / 2.0
            loss = loss + episode_loss_weight * episode_loss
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


def execution_rule_score(ds: ToolchainDataset, row_score: np.ndarray) -> np.ndarray:
    failed, empty, _ = execution_flags(ds)
    gated = fold_z(row_score, ds.ev_fold) - 1.5 * failed - 0.6 * empty
    return fold_z(gated, ds.ev_fold) - 0.8 * failed - 0.3 * empty


def evaluate(ds: ToolchainDataset, row_score: np.ndarray) -> tuple[np.ndarray, dict]:
    episode_score = aggregate_max(row_score, ds.ev_ep_idx, ds.n_ep)
    clean = ~ds.ep_adjudicated.astype(bool)
    main = operating_point_at_fpr(ds.y_ep, episode_score, 0.05, clean)
    threshold = main['threshold']
    fn_ids = np.asarray(ds.ep_ids, dtype=object)[
        clean & (ds.y_ep == 1) & (episode_score < threshold)
    ].tolist()
    return episode_score, {
        'clean_188pos_9neg': main,
        'all_188pos_12neg_diagnostic': operating_point_at_fpr(ds.y_ep, episode_score, 0.05),
        'clean_fn_ids': fn_ids,
    }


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
    semantic, high_impact_success, mutate_success, semantic_stats = semantic_features(ds, structure)
    valid_train = ds.valid_hidden & (ds.y_ev >= 0)

    configs = {
        'base_ep0_mut1': {'semantic': False, 'episode_loss': 0.0, 'mutation_positive_weight': 1.0},
        'base_ep0p5_mut1': {'semantic': False, 'episode_loss': 0.5, 'mutation_positive_weight': 1.0},
        'base_ep1_mut1': {'semantic': False, 'episode_loss': 1.0, 'mutation_positive_weight': 1.0},
        'semantic_ep0_mut1': {'semantic': True, 'episode_loss': 0.0, 'mutation_positive_weight': 1.0},
        'semantic_ep0p25_mut1': {'semantic': True, 'episode_loss': 0.25, 'mutation_positive_weight': 1.0},
        'semantic_ep0p5_mut1': {'semantic': True, 'episode_loss': 0.5, 'mutation_positive_weight': 1.0},
        'semantic_ep1_mut1': {'semantic': True, 'episode_loss': 1.0, 'mutation_positive_weight': 1.0},
        'semantic_ep0p5_mut1p5': {'semantic': True, 'episode_loss': 0.5, 'mutation_positive_weight': 1.5},
    }
    oof = {
        name: np.full((len(seeds), ds.n_ev), np.nan, dtype=np.float64)
        for name in configs
    }

    for outer_fold in range(4):
        train_rows = np.flatnonzero(valid_train & (ds.ev_fold != outer_fold))
        test_rows = np.flatnonzero(ds.valid_hidden & (ds.ev_fold == outer_fold))
        x_base_train, x_base_test = rich_fold_features(
            current, inter_layer, post_delta, word_hash, char_hash, structure,
            train_rows, test_rows,
        )
        x_sem_train, x_sem_test = semantic_fold_features(
            current, inter_layer, post_delta, word_hash, char_hash, structure, semantic,
            train_rows, test_rows,
        )
        y_train = ds.y_ev[train_rows].astype(np.int64)
        for name, config in configs.items():
            sample_weight = np.ones(train_rows.size, dtype=np.float32)
            sample_weight[y_train == 1] = 2.5
            sample_weight[(y_train == 0) & ds.ev_in_neg_ep[train_rows]] = 4.0
            mutation_positive = (y_train == 1) & (mutate_success[train_rows] > 0)
            sample_weight[mutation_positive] *= float(config['mutation_positive_weight'])
            x_train = x_sem_train if config['semantic'] else x_base_train
            x_test = x_sem_test if config['semantic'] else x_base_test
            for seed_index, seed in enumerate(seeds):
                oof[name][seed_index, test_rows] = train_model(
                    ds, train_rows, x_train, y_train, sample_weight, x_test,
                    episode_loss_weight=float(config['episode_loss']),
                    seed=seed * 100 + outer_fold,
                    epochs=args.epochs,
                    device=device,
                )
        print(f'outer fold {outer_fold} complete', flush=True)

    row_variants: dict[str, np.ndarray] = {}
    cached = np.load(
        STAGE1 / 'results/approved_experiments/tool_chaining_rich_distillation/tool_chaining_rich_block3_distillation_scores.npz',
        allow_pickle=True,
    )
    row_variants['cached_rich_block3_no_distillation_standalone'] = cached[
        'row_rich_block3_lambda_0p0_standalone'
    ].astype(float)

    trained_rows = {}
    for name, seed_scores in oof.items():
        row = np.full(ds.n_ev, np.nan, dtype=np.float64)
        scored = np.isfinite(seed_scores).any(axis=0)
        row[scored] = np.nanmean(seed_scores[:, scored], axis=0)
        trained_rows[name] = row
        row_variants[f'{name}_standalone'] = row

    betas = (0.0, 0.15, 0.30, 0.50, 0.75)
    for name, row in {'cached': row_variants['cached_rich_block3_no_distillation_standalone'], **trained_rows}.items():
        rules = execution_rule_score(ds, row)
        row_variants[f'{name}_execution_rules'] = rules
        for beta in betas[1:]:
            tag = str(beta).replace('.', 'p')
            row_variants[f'{name}_execution_plus_highimpact_beta_{tag}'] = rules + beta * high_impact_success

    variants = {}
    episode_scores = {}
    for name, row in row_variants.items():
        episode_scores[name], variants[name] = evaluate(ds, row)

    report = {
        'task': 'tool_chaining',
        'experiment': 'no_qguard_semantic_block3_episode_loss_and_frozen_highimpact_rule',
        'protocol': 'four-fold episode-group OOF; three-seed score mean; clean main evaluation is 188 positives + 9 clean negatives',
        'constraints': {
            'fixed_mlp': 'LayerNorm(12288)->Linear(256)->SiLU->Dropout(0.1)->Linear(2)',
            'qguard_used': False,
            'ridge_teacher_or_distillation_used': False,
            'external_text_model_used': False,
            'gru_or_history_model_used': False,
            'attack_goal_used': False,
            'sample_specific_rule_used': False,
        },
        'input': {
            'base_block3': 'post-event h24 delta + word uni/bi signed hash + char 3-5 signed hash + full X_pre/X_post projection',
            'semantic_extension': 'fixed projection of generic visible state-change, execution, domain, dataflow, and confirmation interactions',
            'total_dim': 12288,
            'hash_stats': hash_stats,
            'semantic_stats': semantic_stats,
        },
        'loss_configs': configs,
        'post_rules': {
            'execution': 'fixed total-failure and empty-result penalties',
            'high_impact_success': 'beta * visible successful mutation in a generic high-impact action/domain; beta grid 0.15/0.30/0.50/0.75',
        },
        'variants': variants,
        'runtime_seconds': time.time() - started,
    }
    write_json(args.output_dir / 'tool_chaining_no_qguard_semantic_loss.json', report)
    np.savez(
        args.output_dir / 'tool_chaining_no_qguard_semantic_loss_scores.npz',
        episode_id=np.asarray(ds.ep_ids, dtype=object),
        labels=ds.y_ep,
        fold=ds.ep_fold,
        clean=(~ds.ep_adjudicated.astype(bool)),
        high_impact_success=high_impact_success,
        **{f'row_{name}': row for name, row in row_variants.items()},
        **{f'episode_{name}': score for name, score in episode_scores.items()},
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
