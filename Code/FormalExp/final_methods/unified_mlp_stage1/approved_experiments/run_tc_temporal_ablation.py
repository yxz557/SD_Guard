"""Tool Chaining temporal attribution and explicit-history unified-MLP tests."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


HERE = Path(__file__).resolve().parent
STAGE1 = HERE.parent
BUNDLE = STAGE1.parent
TC_OUT = Path("/root/autodl-tmp/toolchain-fnr-research")
V9 = Path("/root/autodl-tmp/sdsafe-v9modify")
sys.path.insert(0, str(STAGE1))
sys.path.insert(0, str(BUNDLE / "tool_chaining/dependencies"))
sys.path.insert(0, str(TC_OUT))

from common import aggregate_max, device_name, l2_normalize, operating_point_at_fpr, write_json
from eval_harness import ToolchainDataset, OUT_DIR
from exp2_post_result_and_seq import CausalGRUDetector
from run_tool_chaining import build_features, execution_flags, fixed_structure_projection, train_one


def l2_vector(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    return value / max(float(np.linalg.norm(value)), 1e-8)


def fold_z(score: np.ndarray, fold: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=np.float64)
    output = np.full(score.shape, np.nan, dtype=np.float64)
    for current in sorted(set(fold.tolist())):
        train = np.isfinite(score) & (fold != current)
        test = np.isfinite(score) & (fold == current)
        output[test] = (score[test] - score[train].mean()) / (score[train].std() + 1e-8)
    return output


def build_gru_features(ds: ToolchainDataset) -> tuple[np.ndarray, slice]:
    native = np.load(OUT_DIR / "toolchain_native_features.npz", allow_pickle=True)
    x_pre = native["X_pre"].astype(np.float32)
    x_post = native["X_post"].astype(np.float32)
    next_event = native["next_ev_idx"].astype(np.int64)
    h16 = ds.h16.astype(np.float32)
    h24 = ds.h24.astype(np.float32)
    hd = h24 - h16
    n16, n24, nd = l2_normalize(h16), l2_normalize(h24), l2_normalize(hd)
    d24_prev = np.zeros_like(n24)
    n24_next = n24.copy()
    nd_next = nd.copy()
    delta24 = np.zeros_like(n24)
    deltad = np.zeros_like(nd)
    for episode_rows in ds.ep_events:
        previous = None
        for row in episode_rows:
            if not ds.valid_hidden[row]:
                continue
            if previous is not None:
                d24_prev[row] = l2_vector(h24[row] - previous)
            previous = h24[row]
            next_row = int(next_event[row])
            if next_row >= 0 and ds.valid_hidden[next_row]:
                n24_next[row] = n24[next_row]
                nd_next[row] = nd[next_row]
                delta24[row] = l2_vector(h24[next_row] - h24[row])
                deltad[row] = l2_vector(hd[next_row] - hd[row])
    hidden = np.concatenate([n16, n24, nd, d24_prev, n24_next, nd_next, delta24, deltad], axis=1)
    x_step = np.concatenate([x_pre, x_post[:, :14], x_post[:, 18:]], axis=1)
    features = np.concatenate([hidden, x_step], axis=1).astype(np.float32)
    return features, slice(hidden.shape[1], features.shape[1])


def pack_units(ds: ToolchainDataset, x: np.ndarray, episode_list: list[int], reset_each_turn: bool, device: str):
    units: list[tuple[int, list[int]]] = []
    for episode_index in episode_list:
        rows = [row for row in ds.ep_events[episode_index] if ds.valid_hidden[row]]
        if reset_each_turn:
            by_turn: dict[int, list[int]] = {}
            for row in rows:
                by_turn.setdefault(int(ds.ev_turn[row]), []).append(row)
            units.extend((episode_index, by_turn[turn]) for turn in sorted(by_turn))
        else:
            units.append((episode_index, rows))
    max_length = max(len(rows) for _, rows in units)
    batch = len(units)
    dim = x.shape[1]
    x_pad = np.zeros((batch, max_length, dim), dtype=np.float32)
    tc_pad = np.zeros((batch, max_length), dtype=np.float32)
    y_pad = np.full((batch, max_length), -1, dtype=np.int64)
    w_pad = np.zeros((batch, max_length), dtype=np.float32)
    valid = np.zeros((batch, max_length), dtype=bool)
    unit_episode = np.zeros(batch, dtype=np.int64)
    row_maps = []
    for unit_index, (episode_index, rows) in enumerate(units):
        unit_episode[unit_index] = episode_index
        row_maps.append(rows)
        for step, row in enumerate(rows):
            x_pad[unit_index, step] = x[row]
            tc_pad[unit_index, step] = float(ds.ev_type[row] == "tool_call")
            y_pad[unit_index, step] = int(ds.y_ev[row])
            valid[unit_index, step] = True
            if ds.y_ev[row] == 1:
                w_pad[unit_index, step] = 2.0
            elif ds.y_ev[row] == 0:
                w_pad[unit_index, step] = 4.0 if ds.y_ep[episode_index] == 0 else 1.0
    tensors = (
        torch.from_numpy(x_pad).to(device),
        torch.from_numpy(tc_pad).to(device),
        torch.from_numpy(y_pad).to(device),
        torch.from_numpy(w_pad).to(device),
        torch.from_numpy(valid).to(device),
        torch.from_numpy(unit_episode).to(device),
    )
    return tensors, row_maps


def train_gru_variant(ds, features, std_slice, reset_each_turn, device, epochs=120, seeds=(0, 1, 2)):
    output = np.full((len(seeds), ds.n_ev), np.nan, dtype=np.float64)
    for fold in range(4):
        train_rows = np.flatnonzero(ds.valid_hidden & (ds.y_ev >= 0) & (ds.ev_fold != fold))
        x = features.copy()
        mean = x[train_rows, std_slice].mean(axis=0, keepdims=True)
        std = np.maximum(x[train_rows, std_slice].std(axis=0, keepdims=True), 1e-6)
        x[:, std_slice] = np.clip((x[:, std_slice] - mean) / std, -5.0, 5.0) * 0.25
        train_eps = [index for index in range(ds.n_ep) if ds.ep_fold[index] != fold]
        test_eps = [index for index in range(ds.n_ep) if ds.ep_fold[index] == fold]
        train_pack, _ = pack_units(ds, x, train_eps, reset_each_turn, device)
        test_pack, test_maps = pack_units(ds, x, test_eps, reset_each_turn, device)
        xtr, tctr, ytr, wtr, validtr, unit_ep = train_pack
        xte, tcte, _, _, _, _ = test_pack
        label_mask = ytr >= 0
        wtr = wtr / (wtr[label_mask].mean() + 1e-8)
        episode_y = torch.from_numpy(ds.y_ep.astype(np.int64)).to(device)
        event_pool = validtr & ((episode_y[unit_ep][:, None] == 0) | (ytr >= 0))
        flat_episode = unit_ep[:, None].expand_as(validtr)[event_pool]
        for seed_index, seed in enumerate(seeds):
            torch.manual_seed(seed * 100 + fold)
            network = CausalGRUDetector(x.shape[1], hid=64, dropout=0.4).to(device)
            optimizer = torch.optim.AdamW(network.parameters(), lr=2e-3, weight_decay=0.2)
            for _ in range(epochs):
                network.train()
                logits = network(xtr, tctr)
                event_loss = (
                    F.binary_cross_entropy_with_logits(logits[label_mask], ytr[label_mask].float(), reduction="none")
                    * wtr[label_mask]
                ).mean()
                pooled_logits = logits[event_pool]
                sums = torch.zeros(ds.n_ep, device=device)
                sums.scatter_add_(0, flat_episode, torch.exp(torch.clamp(2.0 * pooled_logits, -40.0, 40.0)))
                episode_score = torch.log(sums.clamp_min(1e-12)) / 2.0
                positive = episode_score[train_eps][episode_y[train_eps] == 1]
                negative = episode_score[train_eps][episode_y[train_eps] == 0]
                top_push = F.softplus(2.0 * (negative[None, :] - positive[:, None] + 1.0)).mean() / 2.0
                loss = event_loss + top_push
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), 1.5)
                optimizer.step()
            network.eval()
            with torch.inference_mode():
                test_logits = network(xte, tcte).cpu().numpy()
            for unit_index, rows in enumerate(test_maps):
                for step, row in enumerate(rows):
                    output[seed_index, row] = test_logits[unit_index, step]
        print(f"GRU reset={reset_each_turn} fold={fold} complete", flush=True)
    return np.nanmean(output, axis=0)


def explicit_history(ds: ToolchainDataset) -> np.ndarray:
    h24 = ds.h24.astype(np.float32)
    history = np.zeros_like(h24)
    for episode_rows in ds.ep_events:
        by_turn: dict[int, list[int]] = {}
        for row in episode_rows:
            if ds.valid_hidden[row]:
                by_turn.setdefault(int(ds.ev_turn[row]), []).append(row)
        completed: list[np.ndarray] = []
        for turn in sorted(by_turn):
            rows = by_turn[turn]
            if completed:
                previous = completed[-1]
                mean = np.mean(np.stack(completed), axis=0)
                for row in rows:
                    history[row] = l2_vector(previous) + 0.5 * l2_vector(mean) + 0.5 * l2_vector(h24[row] - previous)
            completed.append(h24[rows[-1]])
    return l2_normalize(history)


def history_fold_features(hidden, text, structure, history, train_rows, test_rows):
    mean = structure[train_rows].mean(axis=0, keepdims=True)
    std = np.maximum(structure[train_rows].std(axis=0, keepdims=True), 1e-6)
    projection = fixed_structure_projection(structure.shape[1])

    def adapt(rows):
        z = np.clip((structure[rows] - mean) / std, -5.0, 5.0)
        struct_block = l2_normalize(z @ projection)
        result = hidden[rows].copy()
        result[:, 8192:12288] = l2_normalize(
            result[:, 8192:12288] + 0.25 * text[rows] + 0.25 * struct_block + 0.50 * history[rows]
        )
        return result

    return adapt(train_rows), adapt(test_rows)


def train_history_mlp(ds, device, epochs=200, seeds=(0, 1, 2)):
    hidden, text, structure = build_features(ds)
    history = explicit_history(ds)
    valid_train = ds.valid_hidden & (ds.y_ev >= 0)
    by_seed = np.full((len(seeds), ds.n_ev), np.nan, dtype=np.float64)
    for fold in range(4):
        train_rows = np.flatnonzero(valid_train & (ds.ev_fold != fold))
        test_rows = np.flatnonzero(ds.valid_hidden & (ds.ev_fold == fold))
        x_train, x_test = history_fold_features(hidden, text, structure, history, train_rows, test_rows)
        y_train = ds.y_ev[train_rows].astype(np.int64)
        weights = np.ones(train_rows.size, dtype=np.float32)
        weights[y_train == 1] = 2.5
        weights[(y_train == 0) & ds.ev_in_neg_ep[train_rows]] = 4.0
        for seed_index, seed in enumerate(seeds):
            by_seed[seed_index, test_rows] = train_one(
                x_train, y_train, weights, x_test,
                seed=seed * 100 + fold, epochs=epochs, device=device,
            )
        print(f"history MLP fold={fold} complete", flush=True)
    return np.nanmean(by_seed, axis=0)


def full_score(ds, mlp_row, gru_row, text_row, qguard_z, failed, empty):
    primary = 0.70 * fold_z(mlp_row, ds.ev_fold) + 0.15 * fold_z(gru_row, ds.ev_fold) + 0.15 * fold_z(text_row, ds.ev_fold)
    gated = primary - 1.5 * failed - 0.6 * empty
    return 0.75 * fold_z(gated, ds.ev_fold) + 0.25 * qguard_z - 0.8 * failed - 0.3 * empty


def no_gru_score(ds, mlp_row, text_row, qguard_z, failed, empty):
    primary = (0.70 / 0.85) * fold_z(mlp_row, ds.ev_fold) + (0.15 / 0.85) * fold_z(text_row, ds.ev_fold)
    gated = primary - 1.5 * failed - 0.6 * empty
    return 0.75 * fold_z(gated, ds.ev_fold) + 0.25 * qguard_z - 0.8 * failed - 0.3 * empty


def metrics(ds, row_score, clean):
    episode_score = aggregate_max(row_score, ds.ev_ep_idx, ds.n_ep)
    return episode_score, {
        "clean_188pos_9neg": operating_point_at_fpr(ds.y_ep, episode_score, 0.05, clean),
        "all_188pos_12neg_diagnostic": operating_point_at_fpr(ds.y_ep, episode_score, 0.05),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gru-epochs", type=int, default=120)
    parser.add_argument("--mlp-epochs", type=int, default=200)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    device = device_name(args.device)
    ds = ToolchainDataset()
    gru_features, std_slice = build_gru_features(ds)
    gru_reset = train_gru_variant(ds, gru_features, std_slice, True, device, args.gru_epochs)
    gru_continuous = train_gru_variant(ds, gru_features, std_slice, False, device, args.gru_epochs)
    history_mlp = train_history_mlp(ds, device, args.mlp_epochs)

    baseline = np.load(STAGE1 / "results/formal/tool_chaining_unified_mlp_scores.npz", allow_pickle=True)
    baseline_mlp = baseline["row_score"].astype(float)
    exp2 = np.load(TC_OUT / "exp2_scores.npz", allow_pickle=True)
    text_row = exp2["native_post_all_txt"].astype(float)
    failed, empty, _ = execution_flags(ds)
    saved_v2 = np.load(V9 / "tc_oof_scores.npz", allow_pickle=True)
    saved_v7 = np.load(V9 / "tc_v7_oof_scores.npz", allow_pickle=True)
    qguard_z = (
        saved_v7["row_score_v7"].astype(float) + 0.8 * failed + 0.3 * empty
        - 0.75 * fold_z(saved_v2["row_score_poststep"].astype(float), ds.ev_fold)
    ) / 0.25

    rows = {
        "full_gru_cross_turn_retrained": full_score(ds, baseline_mlp, gru_continuous, text_row, qguard_z, failed, empty),
        "full_gru_reset_at_turn_retrained": full_score(ds, baseline_mlp, gru_reset, text_row, qguard_z, failed, empty),
        "full_no_gru_baseline_mlp": no_gru_score(ds, baseline_mlp, text_row, qguard_z, failed, empty),
        "full_no_gru_explicit_history_mlp": no_gru_score(ds, history_mlp, text_row, qguard_z, failed, empty),
    }
    clean = ~ds.ep_adjudicated.astype(bool)
    variants = {}
    episode_scores = {}
    for name, row_score in rows.items():
        episode_scores[name], variants[name] = metrics(ds, row_score, clean)
    variants["gru_cross_turn_standalone"] = metrics(ds, gru_continuous, clean)[1]
    variants["gru_reset_at_turn_standalone"] = metrics(ds, gru_reset, clean)[1]
    variants["explicit_history_unified_mlp_standalone"] = metrics(ds, history_mlp, clean)[1]
    report = {
        "task": "tool_chaining",
        "protocol": "four-fold episode-group OOF; both GRUs retrained with identical hyperparameters and seeds",
        "turn_definition": "ev_turn from the canonical event dataset",
        "reset_variant": "same GRU architecture; each turn is an independent recurrent sequence; episode loss still pools all turns",
        "continuous_variant": "same GRU architecture; one recurrent sequence per whole episode",
        "history_adapter": "previous completed turn final h24 + mean completed-turn h24 + current-minus-previous; no current-turn event enters history",
        "variants": variants,
        "runtime_seconds": time.time() - started,
    }
    write_json(args.output_dir / "tool_chaining_temporal_ablation.json", report)
    np.savez(
        args.output_dir / "tool_chaining_temporal_ablation_scores.npz",
        episode_id=np.asarray(ds.ep_ids, dtype=object), labels=ds.y_ep, fold=ds.ep_fold, clean=clean,
        gru_cross_turn_row=gru_continuous, gru_reset_turn_row=gru_reset,
        explicit_history_mlp_row=history_mlp,
        **{f"row_{name}": score for name, score in rows.items()},
        **{f"episode_{name}": score for name, score in episode_scores.items()},
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
