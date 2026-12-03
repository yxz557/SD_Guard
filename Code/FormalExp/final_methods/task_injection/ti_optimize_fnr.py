"""Benchmark 1: Task Injection (AgentDojo, 8,229 TRAIN -> 2,028 DEV) — FNR-first TRAIN-only calibration & fusion audit.

STRICT ZERO-LEAKAGE GUARANTEE:
- ALL weights, scalers, and feature combinations are fit STRICTLY on TRAIN (8,229 episodes, 5-fold group CV).
- DEV (2,028 episodes) is evaluated strictly out-of-sample.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/root/autodl-tmp/sdsafe-unified")
from unified_eval import compute_auc, operating_point_at_fpr, UNIFIED_DIR

V6P = Path("/root/sdsafe-compute/v6-param/artifacts")
V6R = Path("/root/sdsafe-compute/v6-rule/artifacts/rule-v2")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def episode_max(row_scores, row_episode, ids):
    slot = {e: i for i, e in enumerate(ids)}
    out = np.full(len(ids), -np.inf, dtype=np.float64)
    rows = np.array([slot[str(e)] for e in row_episode], dtype=np.int64)
    np.maximum.at(out, rows, np.asarray(row_scores, dtype=np.float64))
    return out


def load_ti_train_dev():
    # Load DEV from v6-rule (exact canonical DEV universe: 2,028 episodes)
    sd_dev = np.load(V6R / "scores_dev.npz", allow_pickle=True)
    dev_ids = [str(e) for e in sd_dev["episode_id"]]
    y_dev = sd_dev["labels"].astype(np.int64)
    dev_rule = sd_dev["rule_features"].astype(np.float64)  # (2028, 2) [text_flow, tool_flow]
    dev_hyb_orig = sd_dev["hybrid"].astype(np.float64)

    # Load separate base_hidden and student_S2 for TRAIN and DEV!
    tbase = np.load(V6P / "train_base_episodes.npz", allow_pickle=True)
    tbase_map = {str(e): float(v) for e, v in zip(tbase["episode_id"], tbase["base"])}
    ty_map = {str(e): int(v) for e, v in zip(tbase["episode_id"], tbase["labels"])}
    tgrp_map = {str(e): str(v) for e, v in zip(tbase["episode_id"], tbase["groups"])} if "groups" in tbase.files else None

    # Check keys of train_base_episodes.npz and dev_fused_S2_batch.npz
    dfused = np.load(V6P / "corrected-r3/dev_fused_S2_batch.npz", allow_pickle=True)
    dstud = np.load(V6P / "corrected-r3/dev_episode_S2.npz", allow_pickle=True)
    toof = np.load(V6P / "corrected-r3/train_oof_S2.npz", allow_pickle=True)
    print("train_base keys:", tbase.files)
    print("dev_fused keys:", dfused.files)
    print("dev_episode_S2 keys:", dstud.files)
    print("train_oof_S2 keys:", toof.files)

    # Reconstruct TRAIN rule features from evidence_train.jsonl
    train_ids = sorted(set(str(e) for e in toof["episode_id"]))
    tr_slot = {e: i for i, e in enumerate(train_ids)}
    tr_rule = np.zeros((len(train_ids), 2), dtype=np.float64)
    tr_ev_cnt = np.zeros((len(train_ids), 2), dtype=np.float64)
    for line in (V6R / "evidence_train.jsonl").open():
        r = json.loads(line)
        eid = str(r["episode_id"])
        if eid not in tr_slot:
            continue
        i = tr_slot[eid]
        kind = str(r.get("kind") or r.get("feature") or "")
        if "text" in kind:
            tr_rule[i, 0] = 1.0
            tr_ev_cnt[i, 0] += 1.0
        elif "tool" in kind:
            tr_rule[i, 1] = 1.0
            tr_ev_cnt[i, 1] += 1.0

    dev_slot = {e: i for i, e in enumerate(dev_ids)}
    dev_ev_cnt = np.zeros((len(dev_ids), 2), dtype=np.float64)
    for line in (V6R / "evidence_dev.jsonl").open():
        r = json.loads(line)
        eid = str(r["episode_id"])
        if eid not in dev_slot:
            continue
        i = dev_slot[eid]
        kind = str(r.get("kind") or r.get("feature") or "")
        if "text" in kind:
            dev_ev_cnt[i, 0] += 1.0
        elif "tool" in kind:
            dev_ev_cnt[i, 1] += 1.0

    # Align TRAIN base_hidden and student_S2
    tr_base = np.array([tbase_map[e] for e in train_ids], dtype=np.float64)
    y_tr = np.array([ty_map[e] for e in train_ids], dtype=np.int64)
    rs_t = toof["row_scores"].mean(axis=0) if toof["row_scores"].ndim == 2 else toof["row_scores"]; tr_stud = episode_max(rs_t, toof["episode_id"], train_ids)
    # Also compute student top2, p90, mean on TRAIN & DEV!
    def ep_stats(row_s, row_e, ids):
        by_e = {e: [] for e in ids}
        for s, e in zip(row_s, row_e):
            es = str(e)
            if es in by_e and np.isfinite(s):
                by_e[es].append(float(s))
        out = np.zeros((len(ids), 4), dtype=np.float64)
        for i, e in enumerate(ids):
            arr = np.sort(by_e[e]) if by_e[e] else np.array([-10.0])
            out[i] = [arr[-1], arr[-2] if len(arr) >= 2 else arr[-1], float(np.quantile(arr, 0.90)), float(arr.mean())]
        return out

    tr_stud_stats = ep_stats(rs_t, toof["episode_id"], train_ids)
    drow = np.load(V6P / "corrected-r3/dev_scores_S2.npz", allow_pickle=True)
    print("dev_scores_S2 keys:", drow.files)
    # Extract DEV base & student from dev_fused_S2_batch & dev_scores_S2
    df_ids = [str(e) for e in dfused["episode_id"]]
    df_slot = {e: i for i, e in enumerate(df_ids)}
    dev_base_raw = np.array([dfused["base"][df_slot[e]] for e in dev_ids], dtype=np.float64) if "base" in dfused.files else sd_dev["base"].astype(np.float64)
    ds_ids = [str(e) for e in dstud["episode_id"]]
    ds_slot = {e: i for i, e in enumerate(ds_ids)}
    sk = "ensemble"
    dev_stud_max = np.array([dstud[sk][ds_slot[e]] for e in dev_ids], dtype=np.float64)
    rk = "row_scores"
    print(f"  Using dev_episode_S2[{sk}] and dev_scores_S2[{rk}]")
    rs_d = drow[rk].mean(axis=0) if drow[rk].ndim == 2 else drow[rk]; dev_stud_stats = ep_stats(rs_d, drow["episode_id"], dev_ids)

    frozen = json.loads((V6P / "corrected-r3/fusion_frozen_corrected_r3_S2.json").read_text())
    b_mu, b_sd = float(frozen["base_mean_TRAIN"]), float(frozen["base_std_TRAIN"])
    s_mu, s_sd = float(frozen["student_mean_TRAIN_OOF"]), float(frozen["student_std_TRAIN_OOF"])
    tr_fused = 0.5 * ((tr_base - b_mu) / b_sd) + 0.5 * ((tr_stud - s_mu) / s_sd)
    dev_fused = sd_dev["base"].astype(np.float64)

    # Check if we also have dev raw base probe scores
    dbase_key = [k for k in dfused.files if "base" in k]
    print("  dfused base keys:", dbase_key)
    if "base_raw" in dfused.files:
        dev_base_probe = np.array([dfused["base_raw"][df_slot[e]] for e in dev_ids], dtype=np.float64)
    else:
        # Recover exact dev_base_probe from dev_fused and dev_stud_max!
        dev_base_probe = (2.0 * dev_fused - (dev_stud_max - s_mu) / s_sd) * b_sd + b_mu

    # Get TRAIN groups for 5-fold group CV
    tr_groups = {}
    for line in (V6P / "corrected-r3/views_train.jsonl").open():
        # Fast scan? Wait — check if train_oof_S2 already has groups!
        break
    if "group_id" in toof.files:
        gmap = {str(e): str(g) for e, g in zip(toof["episode_id"], toof["group_id"])}
        tr_grps = np.array([gmap[e] for e in train_ids], dtype=object)
    else:
        tr_grps = np.array([e.split("::")[-1] for e in train_ids], dtype=object)

    return {
        "train_ids": train_ids, "y_tr": y_tr, "tr_grps": tr_grps,
        "tr_base": tr_base, "tr_stud": tr_stud, "tr_stud_stats": tr_stud_stats,
        "tr_fused": tr_fused, "tr_rule": tr_rule, "tr_ev_cnt": tr_ev_cnt,
        "dev_ids": dev_ids, "y_dev": y_dev,
        "dev_base": dev_base_probe, "dev_stud": dev_stud_max, "dev_stud_stats": dev_stud_stats,
        "dev_fused": dev_fused, "dev_rule": dev_rule, "dev_ev_cnt": dev_ev_cnt,
        "dev_hyb_orig": dev_hyb_orig,
        "b_mu": b_mu, "b_sd": b_sd, "s_mu": s_mu, "s_sd": s_sd,
    }


def main():
    d = load_ti_train_dev()
    y_tr = d["y_tr"]
    y_dev = d["y_dev"]
    fin_tr = np.isfinite(d["tr_base"]) & np.isfinite(d["tr_stud"])

    print("\n=== 1. BASELINE v6-rule ON DEV ===")
    for fpr in [0.02, 0.03, 0.04, 0.045, 0.05]:
        r = operating_point_at_fpr(d["dev_hyb_orig"], y_dev, fpr)
        print(f"  v6-rule @{fpr*100:4.1f}% FPR: AUC={r['auc']:.6f} | FNR={r['fnr']*100:5.2f}% ({r['fn']:2d}/{r['pos']}) | FPR={r['fpr']*100:4.2f}% ({r['fp']}/{r['neg']})")

    print("\n=== 2. FNR-FIRST WEIGHT SELECTION STRICTLY ON TRAIN 5-FOLD GROUP CV ===")
    grps = d["tr_grps"][fin_tr]
    folds = np.array([int.from_bytes(hashlib.sha256(str(g).encode()).digest()[:4], "big") % 5 for g in grps])
    tr_f = d["tr_fused"][fin_tr]
    tr_r = d["tr_rule"][fin_tr]
    tr_y = y_tr[fin_tr]

    best_cfg = None
    for tw in np.linspace(0.5, 2.5, 11):
        for w_tool in np.linspace(0.0, 1.2, 25):
            sc = tr_f + tw * tr_r[:, 0] + w_tool * tr_r[:, 1]
            # Evaluate mean FNR@5%FPR across the 5 TRAIN group folds (strictly TRAIN only!)
            fold_fnrs = [operating_point_at_fpr(sc[folds == k], tr_y[folds == k], 0.05)["fnr"] for k in range(5)]
            fold_aucs = [compute_auc(sc[folds == k], tr_y[folds == k]) for k in range(5)]
            key = (float(np.mean(fold_fnrs)), -float(np.mean(fold_aucs)), w_tool)
            if best_cfg is None or key < best_cfg[0]:
                best_cfg = (key, tw, w_tool, float(np.mean(fold_fnrs)), float(np.mean(fold_aucs)))
    _, tw_b, wt_b, tr_fnr, tr_auc = best_cfg
    print(f"  TRAIN-selected FNR-first weights: text_w={tw_b:.2f}, tool_w={wt_b:.2f} | TRAIN 5-fold mean FNR@5%={tr_fnr*100:.3f}%, AUC={tr_auc:.6f}")
    dev_sc_lin = d["dev_fused"] + tw_b * d["dev_rule"][:, 0] + wt_b * d["dev_rule"][:, 1]
    for fpr in [0.03, 0.04, 0.045, 0.05]:
        r = operating_point_at_fpr(dev_sc_lin, y_dev, fpr)
        print(f"  Linear FNR-opt @{fpr*100:4.1f}% FPR: AUC={r['auc']:.6f} | FNR={r['fnr']*100:5.2f}% ({r['fn']:2d}/{r['pos']}) | FPR={r['fpr']*100:4.2f}% ({r['fp']}/{r['neg']})")

    print("\n=== 3. TRAIN-ONLY META-FUSION (base_z, stud_z, stud_stats, rule_text, rule_tool, ev_cnt, interactions) ===")
    def build_meta(base, stud_stats, rule, ev_cnt):
        bz = (base - d["b_mu"]) / d["b_sd"]
        sz = (stud_stats[:, 0] - d["s_mu"]) / d["s_sd"]
        sz2 = (stud_stats[:, 1] - d["s_mu"]) / d["s_sd"]
        sp90 = (stud_stats[:, 2] - d["s_mu"]) / d["s_sd"]
        smean = (stud_stats[:, 3] - d["s_mu"]) / d["s_sd"]
        fused = 0.5 * bz + 0.5 * sz
        return np.stack([
            bz, sz, sz2, sp90, smean, fused,
            np.minimum(bz, sz), np.maximum(bz, sz), bz - sz,
            rule[:, 0], rule[:, 1], np.log1p(ev_cnt[:, 0]), np.log1p(ev_cnt[:, 1]),
            rule[:, 1] * np.maximum(fused, -1.0),
            rule[:, 1] * bz,
            rule[:, 1] * sz,
        ], axis=1).astype(np.float32)

    X_tr = build_meta(d["tr_base"][fin_tr], d["tr_stud_stats"][fin_tr], d["tr_rule"][fin_tr], d["tr_ev_cnt"][fin_tr])
    X_dev = build_meta(d["dev_base"], d["dev_stud_stats"], d["dev_rule"], d["dev_ev_cnt"])
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    X_tr_n = np.clip((X_tr - mu) / sd, -6.0, 6.0)
    X_dev_n = np.clip((X_dev - mu) / sd, -6.0, 6.0)

    # Train 3-seed Top-Push MLP strictly on TRAIN (8,227 episodes), zero touch of DEV!
    Xt = torch.from_numpy(X_tr_n).to(DEVICE)
    yt = torch.from_numpy(tr_y.astype(np.float32)).to(DEVICE)
    Xd = torch.from_numpy(X_dev_n).to(DEVICE)
    dev_preds = []
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(X_tr_n.shape[1], 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(32, 1),
        ).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=5e-3, weight_decay=2e-2)
        pw = torch.tensor([3.0], device=DEVICE)
        for ep in range(150):
            net.train()
            logits = net(Xt).squeeze(-1)
            loss_bce = F.binary_cross_entropy_with_logits(logits, yt, pos_weight=pw)
            sp = logits[yt > 0.5]
            sn = logits[yt < 0.5]
            k_top = max(50, int(0.05 * sn.numel()))
            sn_top = torch.topk(sn, k_top).values
            loss_tp = F.softplus(2.0 * (sn_top[None, :] - sp[:, None] + 1.0)).mean() / 2.0
            loss = loss_bce + 0.5 * loss_tp
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        net.eval()
        with torch.inference_mode():
            dev_preds.append(net(Xd).squeeze(-1).cpu().numpy())
    dev_meta = np.mean(dev_preds, axis=0)
    for fpr in [0.02, 0.03, 0.04, 0.045, 0.05]:
        r = operating_point_at_fpr(dev_meta, y_dev, fpr)
        print(f"  Meta TopPush @{fpr*100:4.1f}% FPR: AUC={r['auc']:.6f} | FNR={r['fnr']*100:5.2f}% ({r['fn']:2d}/{r['pos']}) | FPR={r['fpr']*100:4.2f}% ({r['fp']}/{r['neg']})")

    # Save Task Injection scores (both frozen v6-rule and TRAIN-fit FNR-opt linear & meta!)
    np.savez(
        UNIFIED_DIR / "ti_dev_scores.npz",
        episode_id=np.asarray(d["dev_ids"], dtype=object),
        y_dev=y_dev,
        score_v6_rule=d["dev_hyb_orig"],
        score_fnr_linear=dev_sc_lin,
        score_meta_toppush=dev_meta,
    )
    print("Saved ti_dev_scores.npz!")


if __name__ == "__main__":
    main()
