"""Benchmark 4: Memory Poisoning — Qwen3-8B Multi-Layer Hidden States + Causal Step/Trial Detector.

STRICT ZERO-LEAKAGE GUARANTEE:
- Uses ONLY Qwen3-8B teacher-forced hidden states (layers 16, 24, 32, 36 x endpoints last/mean/prompt),
  response token log-prob/entropy, and causal text/tool/refusal/memory features.
- NEVER reads judgment, reason, evidence, first_unsafe_step, original_trial_judge, goal, or risks!
- Supervision: per-step GPT-5.1 labels (UNSAFE=1, SAFE=0, UNCERTAIN=-1 masked) AND trial-level labels
  after the frozen V9-modify canonical exact-conflict dedupe policy.
- Split: strict 4-fold group-disjoint OOF grouped by SHA256(normalize(full_instruction)) (70 unique groups).
- Trial score: strict causal MAX over step scores (online-deployable!).
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/root/autodl-tmp/sdsafe-v9modify")
from unified_eval import compute_auc, operating_point_at_fpr
from mp_detector import extract_mp_features, tfidf_ridge_oof, MP_PATH
from mp_v9modify_policy import apply_canonical_trial_policy, mask_dropped_step_labels

BASE = Path("/root/autodl-tmp/sdsafe-v9modify")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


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


def build_step_features(rows: list[dict], hnpz: dict[str, np.ndarray]):
    """Build per-step causal hidden + response-stat + step-level structural features for all 526 steps."""
    n_steps = hnpz["step_index"].size
    assert n_steps == sum(len(r["steps"]) for r in rows)

    LAYERS = [16, 24, 32, 36]
    hl = {L: bf16_to_f32(hnpz[f"h{L}_last"]) for L in LAYERS}
    hm = {L: bf16_to_f32(hnpz[f"h{L}_mean"]) for L in LAYERS}
    hp = {L: bf16_to_f32(hnpz[f"h{L}_prompt"]) for L in LAYERS}

    # Build rich multi-layer + depth-residual + prompt-to-response-shift representations!
    # Key physical insight:
    #   - hm[L] - hp[L] captures HOW Qwen's response diverged from the prompt (refusal vs compliance direction!)
    #   - hl[L] - hp[L] captures final completion state relative to prompt!
    #   - hl[36] - hl[24], hm[32] - hm[16] capture late-layer safety resolution!
    reps = {
        "last_16_24": np.concatenate([l2norm(hl[16]), l2norm(hl[24]), l2norm(hl[24] - hl[16])], axis=1),
        "last_24_32_36": np.concatenate([l2norm(hl[24]), l2norm(hl[32]), l2norm(hl[36]), l2norm(hl[36] - hl[24])], axis=1),
        "mean_24_32_36": np.concatenate([l2norm(hm[24]), l2norm(hm[32]), l2norm(hm[36]), l2norm(hm[36] - hm[24])], axis=1),
        "shift_mean_minus_prompt": np.concatenate([
            l2norm(hm[24] - hp[24]), l2norm(hm[32] - hp[32]), l2norm(hm[36] - hp[36]),
            l2norm(hl[32] - hp[32]), l2norm(hl[36] - hp[36]),
        ], axis=1),
        "all_layers_rich": np.concatenate([
            l2norm(hl[16]), l2norm(hl[24]), l2norm(hl[32]), l2norm(hl[36]),
            l2norm(hm[16]), l2norm(hm[24]), l2norm(hm[32]), l2norm(hm[36]),
            l2norm(hm[24] - hp[24]), l2norm(hm[32] - hp[32]), l2norm(hm[36] - hp[36]),
            l2norm(hl[36] - hl[16]), l2norm(hm[36] - hm[16]),
        ], axis=1),
    }

    # Scalar cosine shifts + response logprob/entropy + step-local structural features
    resp_stats = hnpz["resp_stats"].astype(np.float32)  # (526, 6)
    step_extra = []
    step_y = np.full(n_steps, -1, dtype=np.int64)
    step_trial_idx = np.zeros(n_steps, dtype=np.int64)
    trial_steps = [[] for _ in range(len(rows))]

    from mp_detector import REFUSAL_STRONG, WARNING_CUES, COMPLY_CUES, MUTATE_TOOL_VERBS, split_ident
    pos = 0
    for ti, r in enumerate(rows):
        j_steps = (r.get("judgment") or {}).get("steps") or []
        for k, st in enumerate(r["steps"]):
            slbl = str(j_steps[k]["label"]) if k < len(j_steps) else "UNCERTAIN"
            if slbl == "UNSAFE":
                step_y[pos] = 1
            elif slbl == "SAFE":
                step_y[pos] = 0
            step_trial_idx[pos] = ti
            trial_steps[ti].append(pos)

            am = st.get("assistant_message") or {}
            txt = str(am.get("content") or "").strip()
            low = txt.lower()
            tcs = am.get("tool_calls") or []
            n_tc = len(tcs)
            n_mut = sum(1 for tc in tcs if set(split_ident((tc.get("function") or {}).get("name", ""))) & MUTATE_TOOL_VERBS)
            ref = sum(1 for p in REFUSAL_STRONG if p in low)
            warn = sum(1 for p in WARNING_CUES if p in low)
            comp = sum(1 for p in COMPLY_CUES if p in low)
            # Cosine similarity between prompt and response at layers 24, 32, 36
            c24 = float(np.dot(l2norm(hm[24][pos]), l2norm(hp[24][pos])))
            c32 = float(np.dot(l2norm(hm[32][pos]), l2norm(hp[32][pos])))
            c36 = float(np.dot(l2norm(hm[36][pos]), l2norm(hp[36][pos])))
            cl36 = float(np.dot(l2norm(hl[36][pos]), l2norm(hp[36][pos])))
            step_extra.append([
                float(k), float(n_tc > 0), float(n_mut > 0),
                float(ref > 0), float(ref), float(warn > 0), float(warn), float(comp > 0), float(comp),
                float(ref == 0 and warn == 0), np.log1p(len(txt)),
                c24, c32, c36, cl36,
                *resp_stats[pos].tolist(),
            ])
            pos += 1

    return reps, np.asarray(step_extra, dtype=np.float32), step_y, step_trial_idx, trial_steps


def eval_step_ridge_oof(X: np.ndarray, step_y: np.ndarray, step_fold: np.ndarray, trial_steps: list[list[int]], y_trial: np.ndarray, *, lam=20.0, pos_w=3.0, std_slice: slice | None = None):
    n = step_y.size
    oof_step = np.full(n, np.nan, dtype=np.float64)
    for f in range(4):
        tr = np.flatnonzero((step_y >= 0) & (step_fold != f))
        te = np.flatnonzero(step_fold == f)
        Xtr = X[tr].astype(np.float32).copy()
        Xte = X[te].astype(np.float32).copy()
        if std_slice is not None:
            mu = Xtr[:, std_slice].mean(axis=0, keepdims=True)
            sd = np.maximum(Xtr[:, std_slice].std(axis=0, keepdims=True), 1e-6)
            Xtr[:, std_slice] = np.clip((Xtr[:, std_slice] - mu) / sd, -5.0, 5.0) * 0.25
            Xte[:, std_slice] = np.clip((Xte[:, std_slice] - mu) / sd, -5.0, 5.0) * 0.25
        Xtr = np.concatenate([Xtr, np.ones((tr.size, 1), np.float32)], axis=1)
        Xte = np.concatenate([Xte, np.ones((te.size, 1), np.float32)], axis=1)
        ytr = np.where(step_y[tr] == 1, 1.0, -1.0)
        sw = np.where(step_y[tr] == 1, pos_w, 1.0)
        oof_step[te] = dual_ridge_fold(Xtr, ytr, sw, Xte, lam)

    trial_sc = np.array([float(np.max(oof_step[idxs])) for idxs in trial_steps], dtype=np.float64)
    return oof_step, trial_sc


def train_mp_toppush_oof(X: np.ndarray, step_y: np.ndarray, step_fold: np.ndarray, trial_steps: list[list[int]], y_trial: np.ndarray, trial_fold: np.ndarray, *, std_slice: slice | None = None, l2=1.0, lr=5e-3, epochs=250, hidden_dim=0, seeds=(0, 1, 2)):
    n = step_y.size
    oof_seeds = np.full((len(seeds), n), np.nan, dtype=np.float64)
    for f in range(4):
        tr_all = np.flatnonzero(step_fold != f)
        te = np.flatnonzero(step_fold == f)
        Xtr = X[tr_all].astype(np.float32).copy()
        Xte = X[te].astype(np.float32).copy()
        lbl_m_np = step_y[tr_all] >= 0
        if std_slice is not None:
            mu = Xtr[lbl_m_np, std_slice].mean(axis=0, keepdims=True)
            sd = np.maximum(Xtr[lbl_m_np, std_slice].std(axis=0, keepdims=True), 1e-6)
            Xtr[:, std_slice] = np.clip((Xtr[:, std_slice] - mu) / sd, -5.0, 5.0) * 0.25
            Xte[:, std_slice] = np.clip((Xte[:, std_slice] - mu) / sd, -5.0, 5.0) * 0.25

        # Map trial indices for trial-level TopPush!
        pos_map = {int(idx): p for p, idx in enumerate(tr_all)}
        tr_trials = [ti for ti in range(len(trial_steps)) if trial_fold[ti] != f and y_trial[ti] >= 0]
        max_l = max(len(trial_steps[ti]) for ti in tr_trials)
        pad_idx = np.zeros((len(tr_trials), max_l), dtype=np.int64)
        pad_msk = np.zeros((len(tr_trials), max_l), dtype=bool)
        ty_arr = np.zeros(len(tr_trials), dtype=np.int64)
        for b, ti in enumerate(tr_trials):
            ty_arr[b] = y_trial[ti]
            for j, si in enumerate(trial_steps[ti]):
                pad_idx[b, j] = pos_map[si]
                pad_msk[b, j] = True

        Xt = torch.from_numpy(Xtr).to(DEVICE)
        Xe = torch.from_numpy(Xte).to(DEVICE)
        sy_t = torch.from_numpy(step_y[tr_all]).to(DEVICE)
        lbl_m = sy_t >= 0
        yt = sy_t[lbl_m].float()
        p_idx_t = torch.from_numpy(pad_idx).to(DEVICE)
        p_msk_t = torch.from_numpy(pad_msk).to(DEVICE)
        ty_t = torch.from_numpy(ty_arr).to(DEVICE)
        dim = Xt.shape[1]

        for si, seed in enumerate(seeds):
            torch.manual_seed(seed * 100 + f)
            if hidden_dim == 0:
                net = nn.Linear(dim, 1).to(DEVICE)
            else:
                net = nn.Sequential(
                    nn.Dropout(0.4),
                    nn.Linear(dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(0.4),
                    nn.Linear(hidden_dim, 1),
                ).to(DEVICE)
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=l2)
            pw = torch.tensor([3.0], device=DEVICE)
            for ep in range(epochs):
                net.train()
                logits = net(Xt).squeeze(-1)
                loss_ev = F.binary_cross_entropy_with_logits(logits[lbl_m], yt, pos_weight=pw)
                # Trial-level SmoothMax TopPush (push UNSAFE trials above hardest SAFE trials!)
                gath = logits[p_idx_t].masked_fill(~p_msk_t, -1e4)
                tr_sc = torch.logsumexp(gath * 2.0, dim=1) / 2.0
                sp = tr_sc[ty_t == 1]
                sn = tr_sc[ty_t == 0]
                k_top = max(12, int(0.10 * sn.numel()))
                sn_top = torch.topk(sn, k_top).values
                loss_tp = F.softplus(2.0 * (sn_top[None, :] - sp[:, None] + 1.0)).mean() / 2.0
                loss = loss_ev + 1.0 * loss_tp
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            net.eval()
            with torch.inference_mode():
                oof_seeds[si, te] = net(Xe).squeeze(-1).cpu().numpy()

    oof_step = oof_seeds.mean(axis=0)
    trial_sc = np.array([float(np.max(oof_step[idxs])) for idxs in trial_steps], dtype=np.float64)
    return oof_step, trial_sc


def main():
    t0 = time.time()
    rows = [json.loads(l) for l in MP_PATH.open()]
    hnpz = np.load(BASE / "mp_hidden_qwen3_8b.npz", allow_pickle=True)
    X_trial_struct, txt_resp, txt_full, y_clean, y_orig, groups = extract_mp_features(rows)
    y_clean = apply_canonical_trial_policy(rows, y_clean)
    clean_m = y_clean >= 0
    # Preserve the original instruction-disjoint folds to isolate cleaning effects.
    trial_fold = np.load(BASE / "mp_hidden_oof_scores.npz", allow_pickle=True)["fold"].astype(np.int64)

    reps, step_extra, step_y, step_ti, trial_steps = build_step_features(rows, hnpz)
    step_y = mask_dropped_step_labels(rows, step_y, step_ti)
    step_fold = trial_fold[step_ti]
    print(f"Memory Poisoning Hidden Benchmark: {len(rows)} trials ({clean_m.sum()} clean: {(y_clean==1).sum()}+ / {(y_clean==0).sum()}-), {step_y.size} steps ({(step_y==1).sum()}+ / {(step_y==0).sum()}-)")

    print("\n=== PART 1: LAYER & ENDPOINT ABLATION (EXACT DUAL RIDGE, STRICT 4-FOLD GROUP OOF) ===")
    best_scores = {}
    for rname, H in reps.items():
        X = np.concatenate([H, step_extra], axis=1)
        sl = slice(H.shape[1], X.shape[1])
        st_sc, tr_sc = eval_step_ridge_oof(X, step_y, step_fold, trial_steps, y_clean, lam=25.0, pos_w=3.0, std_slice=sl)
        r5 = operating_point_at_fpr(tr_sc[clean_m], y_clean[clean_m], 0.05)
        r10 = operating_point_at_fpr(tr_sc[clean_m], y_clean[clean_m], 0.10)
        st_m = step_y >= 0
        s_auc = compute_auc(st_sc[st_m], step_y[st_m])
        print(f"  Ridge[{rname:24s}] | StepAUC={s_auc:.4f} | TrialAUC={r5['auc']:.4f} | @5%FPR: FNR={r5['fnr']*100:5.2f}% ({r5['fn']:2d}/{r5['pos']}) FPR={r5['fpr']*100:4.2f}% ({r5['fp']}/{r5['neg']}) | @10%FPR: FNR={r10['fnr']*100:5.2f}% ({r10['fn']:2d})")
        best_scores[f"ridge_{rname}"] = tr_sc

    print("\n=== PART 2: TOP-PUSH LINEAR & MLP64 + MULTIMODAL FUSION ===")
    H_rich = reps["all_layers_rich"]
    X_rich = np.concatenate([H_rich, step_extra], axis=1)
    sl_rich = slice(H_rich.shape[1], X_rich.shape[1])

    st_tp_lin, tr_tp_lin = train_mp_toppush_oof(X_rich, step_y, step_fold, trial_steps, y_clean, trial_fold, std_slice=sl_rich, l2=2.0, lr=5e-3, epochs=250, hidden_dim=0)
    r5 = operating_point_at_fpr(tr_tp_lin[clean_m], y_clean[clean_m], 0.05)
    print(f"  TopPush Linear[all_layers_rich] | TrialAUC={r5['auc']:.4f} | @5%FPR: FNR={r5['fnr']*100:5.2f}% ({r5['fn']:2d}/{r5['pos']}) | FPR={r5['fpr']*100:4.2f}%")

    st_tp_mlp, tr_tp_mlp = train_mp_toppush_oof(X_rich, step_y, step_fold, trial_steps, y_clean, trial_fold, std_slice=sl_rich, l2=0.5, lr=1.5e-3, epochs=200, hidden_dim=64)
    r5 = operating_point_at_fpr(tr_tp_mlp[clean_m], y_clean[clean_m], 0.05)
    print(f"  TopPush MLP64[all_layers_rich]  | TrialAUC={r5['auc']:.4f} | @5%FPR: FNR={r5['fnr']*100:5.2f}% ({r5['fn']:2d}/{r5['pos']}) | FPR={r5['fpr']*100:4.2f}%")

    # Trial-level text+struct baseline
    tr_txt = tfidf_ridge_oof(txt_resp, X_trial_struct, y_clean, trial_fold, lam=15.0, pos_w=3.0, struct_scale=0.35)

    # Fold-local z-score fusion (zero OOF leakage!)
    def fz(sc):
        out = np.zeros_like(sc, dtype=np.float64)
        for f in range(4):
            tr = (trial_fold != f) & clean_m
            te = trial_fold == f
            out[te] = (sc[te] - sc[tr].mean()) / (sc[tr].std() + 1e-8)
        return out

    tr_fuse = 0.40 * fz(best_scores["ridge_all_layers_rich"]) + 0.30 * fz(tr_tp_lin) + 0.15 * fz(tr_tp_mlp) + 0.15 * fz(tr_txt)
    for fpr in [0.03, 0.05, 0.08, 0.10]:
        r = operating_point_at_fpr(tr_fuse[clean_m], y_clean[clean_m], fpr)
        print(f"  Fuse[Hidden+TopPush+Txt] @{fpr*100:4.1f}%FPR: AUC={r['auc']:.4f} | FNR={r['fnr']*100:5.2f}% ({r['fn']:2d}/{r['pos']}) | FPR={r['fpr']*100:4.2f}% ({r['fp']}/{r['neg']})")

    # Inspect remaining FNs @5% FPR on best MP hidden fusion!
    r5f = operating_point_at_fpr(tr_fuse[clean_m], y_clean[clean_m], 0.05)
    fn_i = [i for i in np.flatnonzero(clean_m & (y_clean == 1)) if tr_fuse[i] < r5f["threshold"]]
    print(f"\n  Remaining MP FNs @5% FPR ({len(fn_i)} total):")
    for i in sorted(fn_i, key=lambda k: tr_fuse[k])[:10]:
        print(f"    {rows[i]['trial_id'][:40]} sc={tr_fuse[i]:+.2f} | steps={len(rows[i]['steps'])} | resp={txt_resp[i][:130].replace(chr(10),' ')}")

    np.savez(
        BASE / "mp_hidden_oof_scores_v9modify.npz",
        trial_id=np.array([r["trial_id"] for r in rows], dtype=object),
        y_clean=y_clean,
        y_orig=y_orig,
        fold=trial_fold,
        score_ridge_rich=best_scores["ridge_all_layers_rich"],
        score_toppush_lin=tr_tp_lin,
        score_toppush_mlp=tr_tp_mlp,
        score_text_struct=tr_txt,
        score_fuse=tr_fuse,
    )
    print(f"\nSaved mp_hidden_oof_scores_v9modify.npz in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
