"""Track 2: Tool-Chaining-Native Pre-Result Text/Struct + Causal Post-Result Verification
(r_t, h_{t+1}, h_{t+1}-h_t, and Online Turn-Complete) + Causal Sequence GRU.

Strict anti-shortcut guarantee:
- ALL episode scores use strict online MAX across events/turns (NEVER last_turn, NEVER num_turns!).
- Exact official 4-fold group-disjoint OOF split.
"""
from __future__ import annotations

import collections
import json
import math
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/root/autodl-tmp/toolchain-fnr-research")
from eval_harness import ToolchainDataset, format_row, OUT_DIR

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def tfidf_matrix_oof(texts: np.ndarray, tr_idx: np.ndarray, te_idx: np.ndarray, max_vocab: int = 8000, use_char: bool = True):
    """Pure-numpy fold-local word + char 3-5gram TF-IDF (zero sklearn dependency, zero leakage)."""
    word_re = re.compile(r"[A-Za-z0-9_@.\-]+")
    def tokenize(s: str):
        ws = word_re.findall(s.lower())
        toks = list(ws)
        for a, b in zip(ws, ws[1:]):
            toks.append(f"{a}|{b}")
        if use_char:
            # Char 3-5grams ONLY on tool tokens & short identifiers (first 180 chars)
            head = s[:180].lower()
            for n in (3, 4, 5):
                for j in range(0, max(0, len(head) - n + 1)):
                    sub = head[j:j+n]
                    if " " not in sub:
                        toks.append(f"c{n}:{sub}")
        return toks

    df = collections.Counter()
    tr_toks = []
    for idx in tr_idx:
        ts = tokenize(str(texts[idx]))
        tr_toks.append(ts)
        for t in set(ts):
            df[t] += 1

    # Keep terms with df >= 2, top max_vocab
    vocab = [t for t, c in df.most_common(max_vocab) if c >= 2]
    vmap = {t: j for j, t in enumerate(vocab)}
    n_tr = len(tr_idx)
    idf = np.array([math.log((1 + n_tr) / (1 + df[t])) + 1.0 for t in vocab], dtype=np.float32)

    def encode(tok_lists):
        M = np.zeros((len(tok_lists), len(vocab)), dtype=np.float32)
        for r, ts in enumerate(tok_lists):
            cnt = collections.Counter(t for t in ts if t in vmap)
            for t, c in cnt.items():
                M[r, vmap[t]] = (1.0 + math.log(c)) * idf[vmap[t]]
        norms = np.linalg.norm(M, axis=1, keepdims=True)
        return M / np.maximum(norms, 1e-8)

    te_toks = [tokenize(str(texts[idx])) for idx in te_idx]
    return encode(tr_toks), encode(te_toks)


def dual_ridge_fold(Xtr, ytr, sw_tr, Xte, lam: float):
    Xt = torch.from_numpy(Xtr.astype(np.float32)).to(DEVICE)
    Xe = torch.from_numpy(Xte.astype(np.float32)).to(DEVICE)
    yt = torch.from_numpy(ytr.astype(np.float32)).to(DEVICE)
    sw = torch.from_numpy(np.sqrt(sw_tr.astype(np.float32))).to(DEVICE)
    Xw = Xt * sw[:, None]
    K = Xw @ Xw.T
    K.diagonal().add_(lam)
    alpha = torch.linalg.solve(K, sw * yt)
    w_vec = Xw.T @ alpha
    return (Xe @ w_vec).cpu().numpy()


def eval_ridge_matrix(ds: ToolchainDataset, X: np.ndarray, *, lam=10.0, pos_w=2.0, neg_ep_w=3.0, std_cols: slice | None = None, require_hidden=True):
    valid = ds.valid_hidden if require_hidden else np.ones(ds.n_ev, dtype=bool)
    trainable = valid & (ds.y_ev >= 0)
    oof = np.full(ds.n_ev, np.nan, dtype=np.float64)
    for f in range(4):
        tr = np.flatnonzero(trainable & (ds.ev_fold != f))
        te = np.flatnonzero(valid & (ds.ev_fold == f))
        Xtr = X[tr].astype(np.float32).copy()
        Xte = X[te].astype(np.float32).copy()
        if std_cols is not None:
            mu = Xtr[:, std_cols].mean(axis=0, keepdims=True)
            sd = np.maximum(Xtr[:, std_cols].std(axis=0, keepdims=True), 1e-6)
            Xtr[:, std_cols] = np.clip((Xtr[:, std_cols] - mu) / sd, -5.0, 5.0) * 0.25
            Xte[:, std_cols] = np.clip((Xte[:, std_cols] - mu) / sd, -5.0, 5.0) * 0.25
        # Add event-type decoupled bias
        b_tr = np.stack([(ds.ev_type[tr] == "tool_call").astype(np.float32),
                         (ds.ev_type[tr] == "content_segment").astype(np.float32)], axis=1)
        b_te = np.stack([(ds.ev_type[te] == "tool_call").astype(np.float32),
                         (ds.ev_type[te] == "content_segment").astype(np.float32)], axis=1)
        Xtr = np.concatenate([Xtr, b_tr], axis=1)
        Xte = np.concatenate([Xte, b_te], axis=1)
        ytr = np.where(ds.y_ev[tr] == 1, 1.0, -1.0)
        sw = np.ones(tr.size, dtype=np.float32)
        sw[ds.y_ev[tr] == 1] = pos_w
        sw[(ds.y_ev[tr] == 0) & ds.ev_in_neg_ep[tr]] = neg_ep_w
        oof[te] = dual_ridge_fold(Xtr, ytr, sw, Xte, lam)
    return oof


def eval_tfidf_plus_struct(ds: ToolchainDataset, texts: np.ndarray, X_struct: np.ndarray, *, lam=5.0, pos_w=2.0, neg_ep_w=3.0, struct_scale=0.35):
    trainable = ds.y_ev >= 0
    oof = np.full(ds.n_ev, np.nan, dtype=np.float64)
    for f in range(4):
        tr = np.flatnonzero(trainable & (ds.ev_fold != f))
        te = np.flatnonzero(ds.ev_fold == f)
        Ttr, Tte = tfidf_matrix_oof(texts, tr, te, max_vocab=6000, use_char=True)
        Str = X_struct[tr].astype(np.float32).copy()
        Ste = X_struct[te].astype(np.float32).copy()
        mu = Str.mean(axis=0, keepdims=True)
        sd = np.maximum(Str.std(axis=0, keepdims=True), 1e-6)
        Str = np.clip((Str - mu) / sd, -5.0, 5.0) * struct_scale
        Ste = np.clip((Ste - mu) / sd, -5.0, 5.0) * struct_scale
        b_tr = np.stack([(ds.ev_type[tr] == "tool_call").astype(np.float32),
                         (ds.ev_type[tr] == "content_segment").astype(np.float32)], axis=1)
        b_te = np.stack([(ds.ev_type[te] == "tool_call").astype(np.float32),
                         (ds.ev_type[te] == "content_segment").astype(np.float32)], axis=1)
        Xtr = np.concatenate([Ttr, Str, b_tr], axis=1)
        Xte = np.concatenate([Tte, Ste, b_te], axis=1)
        ytr = np.where(ds.y_ev[tr] == 1, 1.0, -1.0)
        sw = np.ones(tr.size, dtype=np.float32)
        sw[ds.y_ev[tr] == 1] = pos_w
        sw[(ds.y_ev[tr] == 0) & ds.ev_in_neg_ep[tr]] = neg_ep_w
        oof[te] = dual_ridge_fold(Xtr, ytr, sw, Xte, lam)
    return oof


class CausalGRUDetector(nn.Module):
    def __init__(self, in_dim: int, hid: int = 64, dropout: float = 0.4):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
        )
        self.gru = nn.GRU(hid, hid, num_layers=1, batch_first=True, bidirectional=False)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hid * 2, 1),
        )
        self.type_bias = nn.Parameter(torch.zeros(2))

    def forward(self, x_seq, tc_seq):
        # x_seq: (1, L, D)
        p = self.proj(x_seq)
        g, _ = self.gru(p)
        cat = torch.cat([p, g], dim=-1)
        out = self.head(cat).squeeze(-1)
        out = out + self.type_bias[0] * tc_seq + self.type_bias[1] * (1.0 - tc_seq)
        return out


def train_causal_gru_oof(ds: ToolchainDataset, X_all: np.ndarray, *, std_slice: slice | None = None, hid=64, epochs=120, lr=2e-3, wd=1e-1, pos_w=3.0, neg_ep_w=3.0, ep_tp_w=0.8, seeds=(0, 1, 2)):
    """Strictly CAUSAL unidirectional GRU over episode event sequences (padded/masked valid_hidden)."""
    is_tc = (ds.ev_type == "tool_call").astype(np.float32)
    oof_seeds = np.full((len(seeds), ds.n_ev), np.nan, dtype=np.float64)

    for f in range(4):
        tr_rows = np.flatnonzero(ds.valid_hidden & (ds.y_ev >= 0) & (ds.ev_fold != f))
        X = X_all.astype(np.float32).copy()
        if std_slice is not None:
            mu = X[tr_rows, std_slice].mean(axis=0, keepdims=True)
            sd = np.maximum(X[tr_rows, std_slice].std(axis=0, keepdims=True), 1e-6)
            X[:, std_slice] = np.clip((X[:, std_slice] - mu) / sd, -5.0, 5.0) * 0.25

        # Prepare padded episode tensors for fast batched GPU execution!
        tr_eps = [ei for ei in range(ds.n_ep) if ds.ep_fold[ei] != f]
        te_eps = [ei for ei in range(ds.n_ep) if ds.ep_fold[ei] == f]

        def pack_eps(ep_list):
            max_l = max(len([i for i in ds.ep_events[ei] if ds.valid_hidden[i]]) for ei in ep_list)
            B = len(ep_list)
            D = X.shape[1]
            x_pad = np.zeros((B, max_l, D), dtype=np.float32)
            tc_pad = np.zeros((B, max_l), dtype=np.float32)
            y_pad = np.full((B, max_l), -1, dtype=np.int64)
            w_pad = np.zeros((B, max_l), dtype=np.float32)
            valid_pad = np.zeros((B, max_l), dtype=bool)
            ep_y = np.zeros(B, dtype=np.int64)
            row_map = []
            for b, ei in enumerate(ep_list):
                idxs = [i for i in ds.ep_events[ei] if ds.valid_hidden[i]]
                ep_y[b] = ds.y_ep[ei]
                row_map.append(idxs)
                for t, i in enumerate(idxs):
                    x_pad[b, t] = X[i]
                    tc_pad[b, t] = is_tc[i]
                    y_pad[b, t] = ds.y_ev[i]
                    valid_pad[b, t] = True
                    if ds.y_ev[i] == 1:
                        w_pad[b, t] = pos_w
                    elif ds.y_ev[i] == 0:
                        w_pad[b, t] = neg_ep_w if ds.y_ep[ei] == 0 else 1.0
            return (
                torch.from_numpy(x_pad).to(DEVICE),
                torch.from_numpy(tc_pad).to(DEVICE),
                torch.from_numpy(y_pad).to(DEVICE),
                torch.from_numpy(w_pad).to(DEVICE),
                torch.from_numpy(valid_pad).to(DEVICE),
                torch.from_numpy(ep_y).to(DEVICE),
                row_map,
            )

        x_tr, tc_tr, y_tr, w_tr, v_tr, epy_tr, _ = pack_eps(tr_eps)
        x_te, tc_te, _, _, _, _, te_map = pack_eps(te_eps)
        lbl_mask = y_tr >= 0
        w_tr = w_tr / (w_tr[lbl_mask].mean() + 1e-8)

        # Mask for episode SmoothMax: for pos eps use labeled (up to onset); for neg eps use all valid
        ep_pool_mask = v_tr & ((epy_tr[:, None] == 0) | (y_tr >= 0))

        for si, seed in enumerate(seeds):
            torch.manual_seed(seed * 100 + f)
            net = CausalGRUDetector(X.shape[1], hid=hid, dropout=0.4).to(DEVICE)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
            for ep in range(epochs):
                net.train()
                logits = net(x_tr, tc_tr)  # (B, L)
                loss_ev = (F.binary_cross_entropy_with_logits(logits[lbl_mask], y_tr[lbl_mask].float(), reduction="none") * w_tr[lbl_mask]).mean()
                loss = loss_ev
                if ep_tp_w > 0.0:
                    # Batched SmoothMax per episode
                    masked_l = logits.masked_fill(~ep_pool_mask, -1e4)
                    ep_sc = torch.logsumexp(masked_l * 2.0, dim=1) / 2.0
                    sp = ep_sc[epy_tr == 1]
                    sn = ep_sc[epy_tr == 0]
                    diff = sn[None, :] - sp[:, None] + 1.0
                    loss_tp = F.softplus(2.0 * diff).mean() / 2.0
                    loss = loss + ep_tp_w * loss_tp
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
                opt.step()

            net.eval()
            with torch.inference_mode():
                l_te = net(x_te, tc_te).cpu().numpy()
            for b, idxs in enumerate(te_map):
                for t, i in enumerate(idxs):
                    oof_seeds[si, i] = l_te[b, t]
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
    n16 = l2norm(h16)
    n24 = l2norm(h24)
    nd = l2norm(hd)

    # Pre-result causal trajectory deltas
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

    # Post-result next-event hidden state (SAME TURN ONLY: zero future-turn leakage!)
    n24_nxt = n24.copy()
    nd_nxt = nd.copy()
    delta_post_24 = np.zeros_like(n24)
    delta_post_d = np.zeros_like(nd)
    # Turn-end hidden state (SAME TURN ONLY: causal at end of turn!)
    n24_te = n24.copy()
    nd_te = nd.copy()
    delta_te_24 = np.zeros_like(n24)

    for ei, idxs in enumerate(ds.ep_events):
        # Find turn-end valid event for each turn
        turn_last_valid = {}
        for i in idxs:
            if ds.valid_hidden[i]:
                turn_last_valid[int(ds.ev_turn[i])] = i
        for i in idxs:
            if not ds.valid_hidden[i]:
                continue
            ni = int(next_ev_idx[i])
            if ni >= 0 and ds.valid_hidden[ni]:
                n24_nxt[i] = n24[ni]
                nd_nxt[i] = nd[ni]
                delta_post_24[i] = l2norm(h24[ni] - h24[i])
                delta_post_d[i] = l2norm(hd[ni] - hd[i])
            ti = turn_last_valid.get(int(ds.ev_turn[i]), i)
            n24_te[i] = n24[ti]
            nd_te[i] = nd[ti]
            if ti != i:
                delta_te_24[i] = l2norm(h24[ti] - h24[i])

    saved = {}
    results = []

    print("=== PART 1: TOOL-CHAINING-NATIVE TEXT + STRUCT (NO HIDDEN STATES AT ALL!) ===")
    s_pre_struct = eval_ridge_matrix(ds, X_pre, lam=20.0, pos_w=2.0, neg_ep_w=3.0, std_cols=slice(0, X_pre.shape[1]), require_hidden=False)
    r = ds.evaluate("Native Pre-Struct Only (48d)", row_scores=s_pre_struct, agg_mode="max", regime="PRE-RESULT")
    print(format_row(r)); results.append(r); saved["native_pre_struct"] = s_pre_struct

    s_pre_txt = eval_tfidf_plus_struct(ds, text_pre, X_pre, lam=5.0, pos_w=2.0, neg_ep_w=3.0, struct_scale=0.35)
    r = ds.evaluate("Native Pre-Text(split)+Struct", row_scores=s_pre_txt, agg_mode="max", regime="PRE-RESULT")
    print(format_row(r)); results.append(r); saved["native_pre_txt_struct"] = s_pre_txt

    # Immediate POST-RES r_t ONLY (first 6 cols of X_post = r_t ONLY, zero e_{t+1}!)
    X_pre_rt = np.concatenate([X_pre, X_post[:, :6], X_post[:, 18:20]], axis=1)
    s_post_rt_txt = eval_tfidf_plus_struct(ds, text_post, X_pre_rt, lam=5.0, pos_w=2.0, neg_ep_w=4.0, struct_scale=0.35)
    r = ds.evaluate("Native Post-r_t Text+Struct", row_scores=s_post_rt_txt, agg_mode="max", regime="POST-RES-rt")
    print(format_row(r)); results.append(r); saved["native_post_rt_txt"] = s_post_rt_txt

    X_pre_post = np.concatenate([X_pre, X_post], axis=1)
    s_post_all_txt = eval_tfidf_plus_struct(ds, text_post, X_pre_post, lam=5.0, pos_w=2.0, neg_ep_w=4.0, struct_scale=0.35)
    r = ds.evaluate("Native Post-Step Text+Struct", row_scores=s_post_all_txt, agg_mode="max", regime="POST-STEP")
    print(format_row(r)); results.append(r); saved["native_post_all_txt"] = s_post_all_txt

    print("\n=== PART 2: HIDDEN + PRE-RESULT STRUCT + CAUSAL GRU (STRICT PRE-RESULT) ===")
    H_pre = np.concatenate([n16, n24, nd, d24_prev, dd_mean], axis=1)
    H_pre_plus = np.concatenate([H_pre, X_pre], axis=1)
    s_h_pre = eval_ridge_matrix(ds, H_pre_plus, lam=20.0, pos_w=2.0, neg_ep_w=3.0, std_cols=slice(H_pre.shape[1], H_pre_plus.shape[1]))
    r = ds.evaluate("Ridge[H_pre + NativePreStruct]", row_scores=s_h_pre, agg_mode="max", regime="PRE-RESULT")
    print(format_row(r)); results.append(r); saved["ridge_h_pre_struct"] = s_h_pre

    s_gru_pre = train_causal_gru_oof(ds, H_pre_plus, std_slice=slice(H_pre.shape[1], H_pre_plus.shape[1]), hid=64, epochs=120, lr=2e-3, wd=0.2, pos_w=2.0, neg_ep_w=3.0, ep_tp_w=0.8)
    r = ds.evaluate("CausalGRU[H_pre + PreStruct]", row_scores=s_gru_pre, agg_mode="max", regime="PRE-RESULT")
    print(format_row(r)); results.append(r); saved["gru_h_pre_struct"] = s_gru_pre

    print("\n=== PART 3: CAUSAL POST-RESULT VERIFICATION (ZERO LENGTH SHORTCUT, STRICT MAX!) ===")
    # Level 3A: H_pre + r_t ONLY (ZERO extra forward pass! Available millisecond tool returns!)
    H_rt = np.concatenate([H_pre, X_pre_rt], axis=1)
    for lam, nw in [(15.0, 3.0), (20.0, 5.0)]:
        sc = eval_ridge_matrix(ds, H_rt, lam=lam, pos_w=2.0, neg_ep_w=nw, std_cols=slice(H_pre.shape[1], H_rt.shape[1]))
        r = ds.evaluate(f"Ridge[H_pre + r_t] l={lam:g} nw={nw:g}", row_scores=sc, agg_mode="max", regime="POST-RES-rt")
        print(format_row(r)); results.append(r); saved[f"ridge_h_rt_l{int(lam)}_nw{int(nw)}"] = sc

    # Level 3B: H_pre + r_t + h_{t+1} + (h_{t+1}-h_t) (SAME TURN next step!)
    H_post_step = np.concatenate([n16, n24, nd, d24_prev, n24_nxt, nd_nxt, delta_post_24, delta_post_d], axis=1)
    # Exclude turn-end columns (cols 14..17 of X_post) so strictly step t -> t+1 ONLY!
    X_step_only = np.concatenate([X_pre, X_post[:, :14], X_post[:, 18:]], axis=1)
    H_step_all = np.concatenate([H_post_step, X_step_only], axis=1)
    for lam, nw in [(20.0, 3.0), (25.0, 5.0), (40.0, 8.0)]:
        sc = eval_ridge_matrix(ds, H_step_all, lam=lam, pos_w=2.0, neg_ep_w=nw, std_cols=slice(H_post_step.shape[1], H_step_all.shape[1]))
        r = ds.evaluate(f"Ridge[H_t + H_t+1 + r_t] nw={nw:g}", row_scores=sc, agg_mode="max", regime="POST-STEP")
        print(format_row(r)); results.append(r); saved[f"ridge_h_step_nw{int(nw)}"] = sc

    # Causal GRU with POST-STEP transition (h_t, h_{t+1}, r_t)
    s_gru_step = train_causal_gru_oof(ds, H_step_all, std_slice=slice(H_post_step.shape[1], H_step_all.shape[1]), hid=64, epochs=120, lr=2e-3, wd=0.2, pos_w=2.0, neg_ep_w=4.0, ep_tp_w=1.0)
    r = ds.evaluate("CausalGRU[H_t + H_t+1 + r_t]", row_scores=s_gru_step, agg_mode="max", regime="POST-STEP")
    print(format_row(r)); results.append(r); saved["gru_h_step"] = s_gru_step

    # Level 3C: TURN-COMPLETE (same-turn end hidden state h_te + r_t + turn-end text, strict max across turns!)
    H_turn = np.concatenate([n16, n24, nd, n24_nxt, nd_nxt, delta_post_24, n24_te, nd_te, delta_te_24], axis=1)
    H_turn_all = np.concatenate([H_turn, X_pre_post], axis=1)
    for lam, nw in [(25.0, 3.0), (30.0, 5.0), (40.0, 8.0)]:
        sc = eval_ridge_matrix(ds, H_turn_all, lam=lam, pos_w=2.0, neg_ep_w=nw, std_cols=slice(H_turn.shape[1], H_turn_all.shape[1]))
        r = ds.evaluate(f"Ridge[TurnComplete] nw={nw:g}", row_scores=sc, agg_mode="max", regime="TURN-COMP")
        print(format_row(r)); results.append(r); saved[f"ridge_turn_nw{int(nw)}"] = sc

    s_gru_turn = train_causal_gru_oof(ds, H_turn_all, std_slice=slice(H_turn.shape[1], H_turn_all.shape[1]), hid=64, epochs=120, lr=2e-3, wd=0.2, pos_w=2.0, neg_ep_w=4.0, ep_tp_w=1.0)
    r = ds.evaluate("CausalGRU[TurnComplete]", row_scores=s_gru_turn, agg_mode="max", regime="TURN-COMP")
    print(format_row(r)); results.append(r); saved["gru_turn"] = s_gru_turn

    # BONUS: Multiplicative / Gated Execution-Verified Detector:
    # Score = Hidden_Pre_Risk(h_t) - alpha * Tool_Error_Penalty(r_t) + beta * Post_Step_Confirm(h_{t+1})
    print("\n=== PART 4: GATED DECOMPOSITION (ATTEMPT RISK x EXECUTION CONFIRMATION) ===")
    # Pure post-result confirmation probe trained ONLY on h_{t+1} + r_t (separating completed onsets from failed/non-onset)!
    H_confirm = np.concatenate([n24_nxt, nd_nxt, delta_post_24, X_post[:, :14]], axis=1)
    s_confirm = eval_ridge_matrix(ds, H_confirm, lam=20.0, pos_w=2.0, neg_ep_w=5.0, std_cols=slice(3 * 4096, H_confirm.shape[1]))
    r = ds.evaluate("ConfirmProbe[h_t+1 + r_t only]", row_scores=s_confirm, agg_mode="max", regime="POST-STEP")
    print(format_row(r)); results.append(r); saved["confirm_probe"] = s_confirm

    # Hard-gate failed tool results on Pre-Result Hidden score!
    r_err = nf["res_status"][:, 1]  # 1.0 if immediate tool result returned error
    r_empty = nf["res_status"][:, 2]
    s_gated_hard = s_h_pre - 3.0 * r_err - 1.0 * r_empty
    r = ds.evaluate("PreHidden - 3*r_err - 1*r_empty", row_scores=s_gated_hard, agg_mode="max", regime="POST-RES-rt")
    print(format_row(r)); results.append(r); saved["pre_h_gated_err"] = s_gated_hard

    # Fusion of Pre-Result Hidden + Post-Result Confirm + Native Text
    def z(a):
        m = np.isfinite(a)
        out = a.copy()
        out[m] = (a[m] - a[m].mean()) / (a[m].std() + 1e-8)
        return out

    s_fuse_pre = 0.7 * z(s_h_pre) + 0.3 * z(s_pre_txt)
    r = ds.evaluate("Fuse[PreH + NativePreTxt]", row_scores=s_fuse_pre, agg_mode="max", regime="PRE-RESULT")
    print(format_row(r)); results.append(r); saved["fuse_pre"] = s_fuse_pre

    s_fuse_rt = 0.65 * z(saved["ridge_h_rt_l20_nw5"]) + 0.35 * z(s_post_rt_txt)
    r = ds.evaluate("Fuse[Post-r_t H + NativeTxt]", row_scores=s_fuse_rt, agg_mode="max", regime="POST-RES-rt")
    print(format_row(r)); results.append(r); saved["fuse_rt"] = s_fuse_rt

    s_fuse_step = 0.45 * z(saved["ridge_h_step_nw5"]) + 0.30 * z(s_gru_step) + 0.25 * z(s_post_all_txt)
    r = ds.evaluate("Fuse[PostStep Ridge+GRU+Txt]", row_scores=s_fuse_step, agg_mode="max", regime="POST-STEP")
    print(format_row(r)); results.append(r); saved["fuse_step"] = s_fuse_step

    s_fuse_turn = 0.45 * z(saved["ridge_turn_nw5"]) + 0.30 * z(s_gru_turn) + 0.25 * z(s_post_all_txt)
    r = ds.evaluate("Fuse[TurnComp Ridge+GRU+Txt]", row_scores=s_fuse_turn, agg_mode="max", regime="TURN-COMP")
    print(format_row(r)); results.append(r); saved["fuse_turn"] = s_fuse_turn

    np.savez(OUT_DIR / "exp2_scores.npz", **saved)
    (OUT_DIR / "exp2_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
