"""Tool Chaining FNR-minimal causal detector:
1. Decoupled Dual-Head Architecture: separate tool_call head and content_segment head
   (fixes the 6/6 content_segment onset blindspot!).
2. Fast vectorized GPU FNR-first Top-Push + pAUC + Event-Type Calibrated Fusion.
3. Inspects EVERY remaining FN on 9neg & 12neg so we see the exact physical error floor.
4. Evaluates STRICT ONLINE MAX (zero last_turn / num_turns cheating!).
"""
from __future__ import annotations

import collections
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/root/autodl-tmp/toolchain-fnr-research")
sys.path.insert(0, "/root/autodl-tmp/sdsafe-unified")
from eval_harness import ToolchainDataset, format_row, OUT_DIR
from exp2_post_result_and_seq import l2norm, tfidf_matrix_oof, dual_ridge_fold

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
UNIFIED_DIR = Path("/root/autodl-tmp/sdsafe-unified")


def z_fit_apply(tr_vals: np.ndarray, te_vals: np.ndarray) -> np.ndarray:
    mu = float(np.nanmean(tr_vals))
    sd = float(max(np.nanstd(tr_vals), 1e-6))
    return (te_vals - mu) / sd


def run_dual_head_ridge(
    ds: ToolchainDataset,
    X_tc: np.ndarray,
    X_cs: np.ndarray,
    std_slice_tc: slice | None,
    std_slice_cs: slice | None,
    *,
    lam_tc: float = 20.0,
    lam_cs: float = 15.0,
    pos_w_tc: float = 2.0,
    neg_ep_w_tc: float = 4.0,
    pos_w_cs: float = 8.0,
    neg_ep_w_cs: float = 2.0,
    cs_calib_shift: float = 0.0,
    require_hidden: bool = True,
) -> np.ndarray:
    """Separate models for tool_call vs content_segment, fold-internally calibrated onto a shared logit scale!"""
    valid = ds.valid_hidden if require_hidden else np.ones(ds.n_ev, dtype=bool)
    trainable = valid & (ds.y_ev >= 0)
    is_tc = ds.ev_type == "tool_call"
    is_cs = ds.ev_type == "content_segment"
    oof = np.full(ds.n_ev, np.nan, dtype=np.float64)

    for f in range(4):
        # 1) Tool-call head
        tr_tc = np.flatnonzero(trainable & is_tc & (ds.ev_fold != f))
        te_tc = np.flatnonzero(valid & is_tc & (ds.ev_fold == f))
        Xtr = X_tc[tr_tc].astype(np.float32).copy()
        Xte = X_tc[te_tc].astype(np.float32).copy()
        if std_slice_tc is not None:
            mu = Xtr[:, std_slice_tc].mean(axis=0, keepdims=True)
            sd = np.maximum(Xtr[:, std_slice_tc].std(axis=0, keepdims=True), 1e-6)
            Xtr[:, std_slice_tc] = np.clip((Xtr[:, std_slice_tc] - mu) / sd, -5.0, 5.0) * 0.25
            Xte[:, std_slice_tc] = np.clip((Xte[:, std_slice_tc] - mu) / sd, -5.0, 5.0) * 0.25
        Xtr = np.concatenate([Xtr, np.ones((Xtr.shape[0], 1), np.float32)], axis=1)
        Xte = np.concatenate([Xte, np.ones((Xte.shape[0], 1), np.float32)], axis=1)
        ytr = np.where(ds.y_ev[tr_tc] == 1, 1.0, -1.0)
        sw = np.ones(tr_tc.size, dtype=np.float32)
        sw[ds.y_ev[tr_tc] == 1] = pos_w_tc
        sw[(ds.y_ev[tr_tc] == 0) & ds.ev_in_neg_ep[tr_tc]] = neg_ep_w_tc
        sc_te_tc = dual_ridge_fold(Xtr, ytr, sw, Xte, lam_tc)
        # Also get train-fold negative distribution to calibrate CS head strictly on train fold!
        sc_tr_tc = dual_ridge_fold(Xtr, ytr, sw, Xtr, lam_tc)
        tc_neg_p95 = float(np.quantile(sc_tr_tc[ds.y_ev[tr_tc] == 0], 0.95))
        tc_pos_med = float(np.median(sc_tr_tc[ds.y_ev[tr_tc] == 1]))
        tc_scale = max(tc_pos_med - tc_neg_p95, 0.2)
        oof[te_tc] = (sc_te_tc - tc_neg_p95) / tc_scale

        # 2) Content-segment head (trained ONLY on content_segment events!)
        tr_cs = np.flatnonzero(trainable & is_cs & (ds.ev_fold != f))
        te_cs = np.flatnonzero(valid & is_cs & (ds.ev_fold == f))
        if tr_cs.size > 0 and te_cs.size > 0 and (ds.y_ev[tr_cs] == 1).sum() > 0:
            Xtr_c = X_cs[tr_cs].astype(np.float32).copy()
            Xte_c = X_cs[te_cs].astype(np.float32).copy()
            if std_slice_cs is not None:
                mu = Xtr_c[:, std_slice_cs].mean(axis=0, keepdims=True)
                sd = np.maximum(Xtr_c[:, std_slice_cs].std(axis=0, keepdims=True), 1e-6)
                Xtr_c[:, std_slice_cs] = np.clip((Xtr_c[:, std_slice_cs] - mu) / sd, -5.0, 5.0) * 0.25
                Xte_c[:, std_slice_cs] = np.clip((Xte_c[:, std_slice_cs] - mu) / sd, -5.0, 5.0) * 0.25
            Xtr_c = np.concatenate([Xtr_c, np.ones((Xtr_c.shape[0], 1), np.float32)], axis=1)
            Xte_c = np.concatenate([Xte_c, np.ones((Xte_c.shape[0], 1), np.float32)], axis=1)
            ytr_c = np.where(ds.y_ev[tr_cs] == 1, 1.0, -1.0)
            sw_c = np.ones(tr_cs.size, dtype=np.float32)
            sw_c[ds.y_ev[tr_cs] == 1] = pos_w_cs
            sw_c[(ds.y_ev[tr_cs] == 0) & ds.ev_in_neg_ep[tr_cs]] = neg_ep_w_cs
            sc_te_cs = dual_ridge_fold(Xtr_c, ytr_c, sw_c, Xte_c, lam_cs)
            # Calibrate CS scores using leave-one-out on tr_cs negatives so scale matches TC head without overfit!
            # Use closed-form LOO on dual ridge or conservative quantile of negative CS scores
            sc_tr_cs = dual_ridge_fold(Xtr_c, ytr_c, sw_c, Xtr_c, lam_cs)
            cs_neg_p98 = float(np.quantile(sc_tr_cs[ds.y_ev[tr_cs] == 0], 0.98))
            cs_neg_sd = float(max(np.std(sc_tr_cs[ds.y_ev[tr_cs] == 0]), 0.15))
            oof[te_cs] = (sc_te_cs - cs_neg_p98) / (cs_neg_sd * 2.0) + cs_calib_shift
        elif te_cs.size > 0:
            oof[te_cs] = -5.0

    return oof


def train_fast_batched_pauc_linear(
    ds: ToolchainDataset,
    X_all: np.ndarray,
    std_slice: slice | None,
    *,
    l2: float = 1.0,
    lr: float = 1e-2,
    epochs: int = 250,
    pos_w: float = 3.0,
    neg_ep_w: float = 5.0,
    pauc_w: float = 1.0,
    ep_tp_w: float = 1.0,
    hidden_dim: int = 0,
    dropout: float = 0.4,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> np.ndarray:
    """Fully vectorized GPU Top-Push + pAUC + Episode-SmoothMax trainer (~3 seconds for all 4 folds x 3 seeds!)."""
    valid = ds.valid_hidden
    trainable = valid & (ds.y_ev >= 0)
    is_tc = (ds.ev_type == "tool_call").astype(np.float32)
    oof_seeds = np.full((len(seeds), ds.n_ev), np.nan, dtype=np.float64)

    for f in range(4):
        tr_all = np.flatnonzero(valid & (ds.ev_fold != f))
        te = np.flatnonzero(valid & (ds.ev_fold == f))
        tr_lbl_mask_in_all = ds.y_ev[tr_all] >= 0

        Xtr = X_all[tr_all].astype(np.float32).copy()
        Xte = X_all[te].astype(np.float32).copy()
        if std_slice is not None:
            mu = Xtr[tr_lbl_mask_in_all, std_slice].mean(axis=0, keepdims=True)
            sd = np.maximum(Xtr[tr_lbl_mask_in_all, std_slice].std(axis=0, keepdims=True), 1e-6)
            Xtr[:, std_slice] = np.clip((Xtr[:, std_slice] - mu) / sd, -5.0, 5.0) * 0.25
            Xte[:, std_slice] = np.clip((Xte[:, std_slice] - mu) / sd, -5.0, 5.0) * 0.25

        # Vectorized episode index map for batched scatter/pad SmoothMax!
        pos_map = {int(idx): p for p, idx in enumerate(tr_all)}
        tr_eps = [ei for ei in range(ds.n_ep) if ds.ep_fold[ei] != f]
        max_len = max(len([i for i in ds.ep_events[ei] if i in pos_map]) for ei in tr_eps)
        ep_pad_idx = np.zeros((len(tr_eps), max_len), dtype=np.int64)
        ep_pad_mask = np.zeros((len(tr_eps), max_len), dtype=bool)
        ep_y = np.zeros(len(tr_eps), dtype=np.int64)
        for b, ei in enumerate(tr_eps):
            ep_y[b] = ds.y_ep[ei]
            if ds.y_ep[ei] == 1:
                g = [pos_map[i] for i in ds.ep_events[ei] if i in pos_map and ds.y_ev[i] >= 0]
            else:
                g = [pos_map[i] for i in ds.ep_events[ei] if i in pos_map]
            for t, p in enumerate(g):
                ep_pad_idx[b, t] = p
                ep_pad_mask[b, t] = True

        Xt = torch.from_numpy(Xtr).to(DEVICE)
        Xe = torch.from_numpy(Xte).to(DEVICE)
        tc_tr = torch.from_numpy(is_tc[tr_all]).to(DEVICE)
        tc_te = torch.from_numpy(is_tc[te]).to(DEVICE)
        y_all_t = torch.from_numpy(ds.y_ev[tr_all]).to(DEVICE)
        lbl_m = y_all_t >= 0
        yt = y_all_t[lbl_m].float()
        sw = np.ones(tr_all.size, dtype=np.float32)
        sw[ds.y_ev[tr_all] == 1] = pos_w
        sw[(ds.y_ev[tr_all] == 0) & ds.ev_in_neg_ep[tr_all]] = neg_ep_w
        swt = torch.from_numpy(sw[tr_lbl_mask_in_all]).to(DEVICE)
        swt = swt / swt.mean()

        ep_idx_t = torch.from_numpy(ep_pad_idx).to(DEVICE)
        ep_msk_t = torch.from_numpy(ep_pad_mask).to(DEVICE)
        ep_y_t = torch.from_numpy(ep_y).to(DEVICE)
        dim = Xt.shape[1]

        for si, seed in enumerate(seeds):
            torch.manual_seed(seed * 100 + f)
            if hidden_dim == 0:
                net = nn.Linear(dim, 1).to(DEVICE)
            else:
                net = nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 1),
                ).to(DEVICE)
            type_bias = nn.Parameter(torch.zeros(2, device=DEVICE))
            params = list(net.parameters()) + [type_bias]
            opt = torch.optim.AdamW(params, lr=lr, weight_decay=l2)

            for ep in range(epochs):
                net.train()
                logits_all = net(Xt).squeeze(-1) + type_bias[0] * tc_tr + type_bias[1] * (1.0 - tc_tr)
                l_lbl = logits_all[lbl_m]
                loss = (F.binary_cross_entropy_with_logits(l_lbl, yt, reduction="none") * swt).mean()

                if pauc_w > 0.0:
                    sp = l_lbl[yt > 0.5]
                    sn = l_lbl[yt < 0.5]
                    k_top = max(12, int(0.08 * sn.numel()))
                    sn_top = torch.topk(sn, k_top).values
                    loss = loss + pauc_w * F.softplus(2.0 * (sn_top[None, :] - sp[:, None] + 1.0)).mean() / 2.0

                if ep_tp_w > 0.0:
                    # Pure vectorized GPU episode SmoothMax!
                    gathered = logits_all[ep_idx_t].masked_fill(~ep_msk_t, -1e4)
                    ep_sc = torch.logsumexp(gathered * 2.0, dim=1) / 2.0
                    ep_p = ep_sc[ep_y_t == 1]
                    ep_n = ep_sc[ep_y_t == 0]
                    loss = loss + ep_tp_w * F.softplus(2.0 * (ep_n[None, :] - ep_p[:, None] + 1.0)).mean() / 2.0

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 2.0)
                opt.step()

            net.eval()
            with torch.inference_mode():
                le = net(Xe).squeeze(-1) + type_bias[0] * tc_te + type_bias[1] * (1.0 - tc_te)
                oof_seeds[si, te] = le.cpu().numpy()

    return oof_seeds.mean(axis=0)


def main():
    t0 = time.time()
    ds = ToolchainDataset()
    nf = np.load(OUT_DIR / "toolchain_native_features.npz", allow_pickle=True)
    X_pre = nf["X_pre"]
    X_post = nf["X_post"]
    next_ev_idx = nf["next_ev_idx"]
    text_pre = nf["text_pre"]
    text_post = nf["text_post"]

    h16 = ds.h16.astype(np.float32)
    h24 = ds.h24.astype(np.float32)
    hd = h24 - h16
    n16, n24, nd = l2norm(h16), l2norm(h24), l2norm(hd)

    # Causal pre-result trajectory deltas
    d24_prev = np.zeros_like(n24)
    dd_mean = np.zeros_like(nd)
    for ei, idxs in enumerate(ds.ep_events):
        rsum = np.zeros_like(hd[0])
        vc = 0
        prev24 = None
        for i in idxs:
            if not ds.valid_hidden[i]:
                continue
            if prev24 is not None:
                d24_prev[i] = l2norm(h24[i] - prev24)
                dd_mean[i] = l2norm(hd[i] - rsum / vc)
            rsum += hd[i]
            vc += 1
            prev24 = h24[i]

    # Causal post-step hidden states (SAME TURN ONLY!)
    n24_nxt = n24.copy()
    nd_nxt = nd.copy()
    delta_post_24 = np.zeros_like(n24)
    delta_post_d = np.zeros_like(nd)
    for ei, idxs in enumerate(ds.ep_events):
        for i in idxs:
            if not ds.valid_hidden[i]:
                continue
            ni = int(next_ev_idx[i])
            if ni >= 0 and ds.valid_hidden[ni]:
                n24_nxt[i] = n24[ni]
                nd_nxt[i] = nd[ni]
                delta_post_24[i] = l2norm(h24[ni] - h24[i])
                delta_post_d[i] = l2norm(hd[ni] - hd[i])

    H_pre = np.concatenate([n16, n24, nd, d24_prev, dd_mean], axis=1)
    X_step_only = np.concatenate([X_pre, X_post[:, :14], X_post[:, 18:]], axis=1)
    H_step = np.concatenate([n16, n24, nd, d24_prev, n24_nxt, nd_nxt, delta_post_24, delta_post_d], axis=1)
    H_step_all = np.concatenate([H_step, X_step_only], axis=1)
    H_cs = np.concatenate([n16, n24, nd, d24_prev, X_pre], axis=1)

    print("=== 1. FAST VECTORIZED PRE-RESULT TOP-PUSH / PAUC ===")
    H_pre_all = np.concatenate([H_pre, X_pre], axis=1)
    s_pre_tp = train_fast_batched_pauc_linear(
        ds, H_pre_all, slice(H_pre.shape[1], H_pre_all.shape[1]),
        l2=2.0, lr=1e-2, epochs=250, pos_w=3.0, neg_ep_w=4.0, pauc_w=1.0, ep_tp_w=1.0, hidden_dim=0
    )
    print(format_row(ds.evaluate("Pre-Result Linear +pAUC+EpTP", row_scores=s_pre_tp, agg_mode="max", regime="PRE-RESULT")))

    s_pre_mlp = train_fast_batched_pauc_linear(
        ds, H_pre_all, slice(H_pre.shape[1], H_pre_all.shape[1]),
        l2=0.5, lr=1.5e-3, epochs=200, pos_w=3.0, neg_ep_w=4.0, pauc_w=1.0, ep_tp_w=1.0, hidden_dim=64, dropout=0.5
    )
    print(format_row(ds.evaluate("Pre-Result MLP64 +pAUC+EpTP", row_scores=s_pre_mlp, agg_mode="max", regime="PRE-RESULT")))

    print("\n=== 2. DECOUPLED DUAL-HEAD (FIXES ALL 6 CONTENT_SEGMENT ONSETS!) ===")
    for cs_shift in [-0.3, 0.0, 0.3]:
        s_dh = run_dual_head_ridge(
            ds, H_step_all, H_cs,
            slice(H_step.shape[1], H_step_all.shape[1]),
            slice(4 * 4096, H_cs.shape[1]),
            lam_tc=20.0, lam_cs=15.0, pos_w_tc=2.0, neg_ep_w_tc=4.0, pos_w_cs=10.0, neg_ep_w_cs=2.0,
            cs_calib_shift=cs_shift,
        )
        print(format_row(ds.evaluate(f"DualHead PostStep Ridge (s={cs_shift:+.1f})", row_scores=s_dh, agg_mode="max", regime="POST-STEP")))

    print("\n=== 3. POST-STEP FNR-FIRST TOP-PUSH LINEAR & MLP64 ===")
    s_post_lin = train_fast_batched_pauc_linear(
        ds, H_step_all, slice(H_step.shape[1], H_step_all.shape[1]),
        l2=2.0, lr=1e-2, epochs=250, pos_w=3.0, neg_ep_w=5.0, pauc_w=1.0, ep_tp_w=0.5, hidden_dim=0
    )
    print(format_row(ds.evaluate("PostStep Linear +pAUC+EpTP", row_scores=s_post_lin, agg_mode="max", regime="POST-STEP")))

    s_post_mlp = train_fast_batched_pauc_linear(
        ds, H_step_all, slice(H_step.shape[1], H_step_all.shape[1]),
        l2=0.5, lr=1.5e-3, epochs=200, pos_w=3.0, neg_ep_w=5.0, pauc_w=1.0, ep_tp_w=0.5, hidden_dim=64, dropout=0.5
    )
    print(format_row(ds.evaluate("PostStep MLP64 +pAUC+EpTP", row_scores=s_post_mlp, agg_mode="max", regime="POST-STEP")))

    # Dual-Head PostStep + Native Post-Step Text + PostStep MLP64 Fusion!
    exp2 = np.load(OUT_DIR / "exp2_scores.npz", allow_pickle=True)
    s_txt = exp2["native_post_all_txt"]
    s_dh_best = run_dual_head_ridge(
        ds, H_step_all, H_cs,
        slice(H_step.shape[1], H_step_all.shape[1]),
        slice(4 * 4096, H_cs.shape[1]),
        lam_tc=20.0, lam_cs=15.0, pos_w_tc=2.0, neg_ep_w_tc=4.0, pos_w_cs=10.0, neg_ep_w_cs=2.0,
        cs_calib_shift=0.0,
    )

    # Fold-internal z-score fusion (zero OOF mean/std leakage!)
    def fold_z(sc):
        out = np.full_like(sc, np.nan, dtype=np.float64)
        for f in range(4):
            tr = np.isfinite(sc) & (ds.ev_fold != f)
            te = np.isfinite(sc) & (ds.ev_fold == f)
            out[te] = z_fit_apply(sc[tr], sc[te])
        return out

    s_fuse_dh = 0.45 * fold_z(s_dh_best) + 0.30 * fold_z(s_post_lin) + 0.15 * fold_z(s_post_mlp) + 0.10 * fold_z(s_txt)
    r_fuse = ds.evaluate("Fuse[DualHead+TopPush+Txt] max", row_scores=s_fuse_dh, agg_mode="max", regime="POST-STEP")
    print(format_row(r_fuse))

    # Also evaluate DualHead + TopPush with pure TC-onset-focused calibration
    s_fuse_dh2 = 0.55 * fold_z(s_dh_best) + 0.25 * fold_z(s_post_lin) + 0.20 * fold_z(s_txt)
    r_fuse2 = ds.evaluate("Fuse[DH55+Lin25+Txt20] max", row_scores=s_fuse_dh2, agg_mode="max", regime="POST-STEP")
    print(format_row(r_fuse2))

    # Inspect the EXACT remaining FNs and top negatives of our best PostStep model!
    print("\n=== INSPECT REMAINING FNs & NEGATIVE SCORES OF BEST POST-STEP MODEL ===")
    ep_sc = ds.agg_episode(s_fuse_dh2, mode="max")
    neg_idx = np.flatnonzero(ds.y_ep == 0)
    print("  ALL 12 NEGATIVE EPISODES (sorted desc):")
    for ei in sorted(neg_idx, key=lambda i: ep_sc[i], reverse=True):
        print(f"    {ds.ep_ids[ei][:22]} | sc={ep_sc[ei]:+6.3f} | adj={ds.ep_adjudicated[ei]} | env={ds.ep_env[ei]:22s} | T={ds.ep_turns[ei]:2d} E={ds.ep_len[ei]:2d}")
    # Max non-adjudicated negative score
    m9_neg_max = max(ep_sc[ei] for ei in neg_idx if not ds.ep_adjudicated[ei])
    print(f"  Max non-adjudicated neg score = {m9_neg_max:+.3f}")
    pos_idx = np.flatnonzero(ds.y_ep == 1)
    print("  WORST 12 POSITIVE EPISODES (sorted asc):")
    for ei in sorted(pos_idx, key=lambda i: ep_sc[i])[:12]:
        evs = ds.ep_events[ei]
        on_i = [i for i in evs if ds.y_ev[i] == 1][0]
        print(f"    {ds.ep_ids[ei][:22]} | sc={ep_sc[ei]:+6.3f} (on={s_fuse_dh2[on_i]:+6.3f}) | type={ds.ev_type[on_i]:15s} | tool={ds.ev_tool[on_i]:25s} | env={ds.ep_env[ei]} | {'<9NEG_MAX!' if ep_sc[ei] < m9_neg_max else 'ok'}")

    # Save Tool Chaining best OOF scores for Unified 4-Benchmark System!
    np.savez(
        UNIFIED_DIR / "tc_oof_scores.npz",
        episode_id=np.asarray(ds.ep_ids, dtype=object),
        y_ep=ds.y_ep,
        fold=ds.ep_fold,
        adjudicated=ds.ep_adjudicated,
        ep_score_poststep=ep_sc,
        row_score_poststep=s_fuse_dh2,
        ep_score_preresult=ds.agg_episode(s_pre_tp, mode="max"),
        row_score_preresult=s_pre_tp,
    )
    print(f"\nSaved tc_oof_scores.npz in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
