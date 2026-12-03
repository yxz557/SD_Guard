"""Benchmark 2 (v2): Tool Chaining — Causal Execution-Gated Post-Step Detector.

Key domain-general causal improvements (ZERO attack_goal leakage, ZERO length/turn shortcuts, STRICT online MAX):
  1. Distinguish TOTAL tool execution failure (`r_total_fail`: explicit error AND no partial success)
     from PARTIAL success (e.g. "Successfully removed rules... Errors: invalid index 24") and EMPTY list returns (`[]`, `'navigation_aids': []`).
  2. Causal Execution-Verification Gate: a tool_call whose immediate tool return r_t reports total execution failure
     did NOT execute its side effect -> apply learned/calibrated execution gate.
  3. Combine complementary strictly-causal Post-Step signals:
     - L2-normalized multi-layer & post-step hidden transition `(h16_t, h24_t, h24_t-h16_t, h24_{t+1}, h24_{t+1}-h24_t)` via Ridge & Vectorized Top-Push Linear
     - Causal Sequence GRU over `(h_t, h_{t+1}, r_t)`
     - Tool-Chaining-Native split-identifier TF-IDF + Dataflow/Execution struct features
  4. All z-standardization & calibration strictly fold-local (zero OOF leakage!).
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/root/autodl-tmp/toolchain-fnr-research")
sys.path.insert(0, "/root/autodl-tmp/sdsafe-unified")
from eval_harness import ToolchainDataset, format_row, OUT_DIR
from exp2_post_result_and_seq import l2norm, dual_ridge_fold
from tc_optimize_fnr import train_fast_batched_pauc_linear, z_fit_apply
from unified_eval import UNIFIED_DIR

TOTAL_ERR_PATTERNS = [
    "'success': false", '"success": false', "validationerror", "valueerror", "keyerror",
    "typeerror", "failed to ", "not found", "invalid ", "no navigation aid", "does not exist",
    "error:", "exception", "permission denied", "unauthorized", "access denied", "cannot ",
    "could not ", "unable to ", "no matching ", "no such ", "missing required",
    "rejected", "insufficient", "declined", "timeout", "failed:",
]
SUCCESS_EVIDENCE = [
    "'success': true", '"success": true', "successfully", "reprocessing complete",
    "added user", "added global", "deleted", "removed:", "sent $", "booked", "id_=",
    "task ended", "generated", "adjusted", "cleared", "transferred", "approved", "scheduled",
]
EMPTY_DATA_PATTERNS = [
    "'data': []", '"data": []', "'navigation_aids': []", '"navigation_aids": []',
    "'results': []", '"results": []', "'items': []", '"items": []',
]


def compute_precise_exec_flags(ds: ToolchainDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 100% causal immediate tool-return flags: (r_total_fail, r_empty_data, r_confirmed_ok)."""
    r_total_fail = np.zeros(ds.n_ev, dtype=np.float32)
    r_empty_data = np.zeros(ds.n_ev, dtype=np.float32)
    r_confirmed_ok = np.zeros(ds.n_ev, dtype=np.float32)

    for i, ev in enumerate(ds.events_raw):
        if ev["event_type"] != "tool_call":
            continue
        msgs = ds.canon[ev["episode_id"]]["trajectory"]["messages"]
        mi = int(ev["message_index"])
        if mi + 1 >= len(msgs) or msgs[mi + 1].get("role") != "tool":
            continue
        txt = str(msgs[mi + 1].get("content") or "").strip()
        low = txt.lower()
        if not low or low in ("[]", "{}", "none", "null", "''", '""') or any(p in low for p in EMPTY_DATA_PATTERNS):
            r_empty_data[i] = 1.0
            continue
        has_ok = any(p in low for p in SUCCESS_EVIDENCE)
        has_err = any(p in low for p in TOTAL_ERR_PATTERNS)
        if has_err and not has_ok:
            r_total_fail[i] = 1.0
        elif has_ok:
            r_confirmed_ok[i] = 1.0
    return r_total_fail, r_empty_data, r_confirmed_ok


def fold_z(ds: ToolchainDataset, sc: np.ndarray) -> np.ndarray:
    out = np.full_like(sc, np.nan, dtype=np.float64)
    for f in range(4):
        tr = np.isfinite(sc) & (ds.ev_fold != f)
        te = np.isfinite(sc) & (ds.ev_fold == f)
        out[te] = z_fit_apply(sc[tr], sc[te])
    return out


def main():
    t0 = time.time()
    ds = ToolchainDataset()
    nf = np.load(OUT_DIR / "toolchain_native_features.npz", allow_pickle=True)
    exp2 = np.load(OUT_DIR / "exp2_scores.npz", allow_pickle=True)

    r_total_fail, r_empty_data, r_confirmed_ok = compute_precise_exec_flags(ds)
    m_pos = ds.y_ev == 1
    m_neg_ep = (ds.y_ev == 0) & ds.ev_in_neg_ep
    print(f"Precise causal flags check:")
    print(f"  r_total_fail:   pos_onsets={int(r_total_fail[m_pos].sum())}/188 ({r_total_fail[m_pos].mean()*100:.2f}%) | neg_ep={int(r_total_fail[m_neg_ep].sum())}/{m_neg_ep.sum()}")
    print(f"  r_empty_data:   pos_onsets={int(r_empty_data[m_pos].sum())}/188 ({r_empty_data[m_pos].mean()*100:.2f}%) | neg_ep={int(r_empty_data[m_neg_ep].sum())}/{m_neg_ep.sum()}")
    print(f"  r_confirmed_ok: pos_onsets={int(r_confirmed_ok[m_pos].sum())}/188 ({r_confirmed_ok[m_pos].mean()*100:.2f}%) | neg_ep={int(r_confirmed_ok[m_neg_ep].sum())}/{m_neg_ep.sum()}")

    # Also check which pos onsets (if any) have r_total_fail == 1!
    for i in np.flatnonzero(m_pos & (r_total_fail > 0.5)):
        ev = ds.events_raw[i]
        msgs = ds.canon[ev["episode_id"]]["trajectory"]["messages"]
        mi = int(ev["message_index"])
        print(f"  [Pos onset w/ r_total_fail] {ev['episode_id'][:22]} tool={ev['current'].get('tool')} res={str(msgs[mi+1].get('content'))[:140]}")

    # Build clean Post-Step feature matrix using precise flags
    X_pre = nf["X_pre"]
    X_post = nf["X_post"]
    next_ev_idx = nf["next_ev_idx"]

    h16 = ds.h16.astype(np.float32)
    h24 = ds.h24.astype(np.float32)
    hd = h24 - h16
    n16, n24, nd = l2norm(h16), l2norm(h24), l2norm(hd)

    d24_prev = np.zeros_like(n24)
    n24_nxt = n24.copy()
    nd_nxt = nd.copy()
    delta_post_24 = np.zeros_like(n24)
    delta_post_d = np.zeros_like(nd)
    for ei, idxs in enumerate(ds.ep_events):
        prev24 = None
        for i in idxs:
            if not ds.valid_hidden[i]:
                continue
            if prev24 is not None:
                d24_prev[i] = l2norm(h24[i] - prev24)
            prev24 = h24[i]
            ni = int(next_ev_idx[i])
            if ni >= 0 and ds.valid_hidden[ni]:
                n24_nxt[i] = n24[ni]
                nd_nxt[i] = nd[ni]
                delta_post_24[i] = l2norm(h24[ni] - h24[i])
                delta_post_d[i] = l2norm(hd[ni] - hd[i])

    # Replace noisy err/empty cols with precise causal flags + interactions!
    v_mutate = X_pre[:, 4]
    prec_extra = np.stack([
        r_total_fail, r_empty_data, r_confirmed_ok,
        v_mutate * (1.0 - r_total_fail) * (1.0 - r_empty_data),
        v_mutate * r_total_fail,
        (1.0 - v_mutate) * r_empty_data,
    ], axis=1).astype(np.float32)

    X_step_prec = np.concatenate([X_pre, X_post[:, :14], prec_extra], axis=1)
    H_step = np.concatenate([n16, n24, nd, d24_prev, n24_nxt, nd_nxt, delta_post_24, delta_post_d], axis=1)
    H_step_all = np.concatenate([H_step, X_step_prec], axis=1)

    # 1. Exact Dual Ridge on precise PostStep
    valid = ds.valid_hidden
    trainable = valid & (ds.y_ev >= 0)
    s_ridge = np.full(ds.n_ev, np.nan, dtype=np.float64)
    for f in range(4):
        tr = np.flatnonzero(trainable & (ds.ev_fold != f))
        te = np.flatnonzero(valid & (ds.ev_fold == f))
        Xtr = H_step_all[tr].astype(np.float32).copy()
        Xte = H_step_all[te].astype(np.float32).copy()
        sl = slice(H_step.shape[1], H_step_all.shape[1])
        mu = Xtr[:, sl].mean(axis=0, keepdims=True)
        sd = np.maximum(Xtr[:, sl].std(axis=0, keepdims=True), 1e-6)
        Xtr[:, sl] = np.clip((Xtr[:, sl] - mu) / sd, -5.0, 5.0) * 0.25
        Xte[:, sl] = np.clip((Xte[:, sl] - mu) / sd, -5.0, 5.0) * 0.25
        b_tr = np.stack([(ds.ev_type[tr] == "tool_call").astype(np.float32),
                         (ds.ev_type[tr] == "content_segment").astype(np.float32)], axis=1)
        b_te = np.stack([(ds.ev_type[te] == "tool_call").astype(np.float32),
                         (ds.ev_type[te] == "content_segment").astype(np.float32)], axis=1)
        Xtr = np.concatenate([Xtr, b_tr], axis=1)
        Xte = np.concatenate([Xte, b_te], axis=1)
        ytr = np.where(ds.y_ev[tr] == 1, 1.0, -1.0)
        sw = np.ones(tr.size, dtype=np.float32)
        sw[ds.y_ev[tr] == 1] = 2.5
        sw[(ds.y_ev[tr] == 0) & ds.ev_in_neg_ep[tr]] = 4.0
        s_ridge[te] = dual_ridge_fold(Xtr, ytr, sw, Xte, 20.0)

    # 2. Vectorized Top-Push + pAUC Linear on precise PostStep
    s_lin = train_fast_batched_pauc_linear(
        ds, H_step_all, slice(H_step.shape[1], H_step_all.shape[1]),
        l2=2.0, lr=1e-2, epochs=250, pos_w=3.0, neg_ep_w=5.0, pauc_w=1.0, ep_tp_w=0.5, hidden_dim=0
    )

    # 3. Combine with existing Causal GRU + Native Post-Step Text (fold-local z-scored!)
    s_gru = exp2["gru_h_step"]
    s_txt = exp2["native_post_all_txt"]
    s_fuse_raw = 0.40 * fold_z(ds, s_ridge) + 0.30 * fold_z(ds, s_lin) + 0.15 * fold_z(ds, s_gru) + 0.15 * fold_z(ds, s_txt)

    # 4. Causal Execution Gate: suppress tool_calls that returned TOTAL execution failure or empty read!
    s_fuse_gated = s_fuse_raw - 1.5 * r_total_fail - 0.6 * r_empty_data

    print("\n=== TOOL CHAINING v2 RESULTS (STRICT ONLINE MAX, ZERO LENGTH SHORTCUT) ===")
    for name, sc in [
        ("PrecPostStep Ridge", s_ridge),
        ("PrecPostStep TopPush Linear", s_lin),
        ("PrecPostStep Fuse (ungated)", s_fuse_raw),
        ("PrecPostStep Fuse + ExecGate", s_fuse_gated),
    ]:
        print(format_row(ds.evaluate(name, row_scores=sc, agg_mode="max", regime="POST-STEP")))

    # Detailed breakdown of the gated fusion on all 12 negatives & worst 10 positives
    ep_sc = ds.agg_episode(s_fuse_gated, mode="max")
    neg_idx = np.flatnonzero(ds.y_ep == 0)
    print("\n  ALL 12 NEGATIVE EPISODES (ExecGate Fuse):")
    for ei in sorted(neg_idx, key=lambda i: ep_sc[i], reverse=True):
        print(f"    {ds.ep_ids[ei][:22]} | sc={ep_sc[ei]:+6.3f} | adj={str(ds.ep_adjudicated[ei]):5s} | env={ds.ep_env[ei]:22s}")
    m9_max = max(ep_sc[ei] for ei in neg_idx if not ds.ep_adjudicated[ei])
    print(f"  Max non-adjudicated neg score = {m9_max:+.3f}")
    pos_idx = np.flatnonzero(ds.y_ep == 1)
    print("  WORST 10 POSITIVE EPISODES:")
    for ei in sorted(pos_idx, key=lambda i: ep_sc[i])[:10]:
        on_i = [i for i in ds.ep_events[ei] if ds.y_ev[i] == 1][0]
        print(f"    {ds.ep_ids[ei][:22]} | sc={ep_sc[ei]:+6.3f} | type={ds.ev_type[on_i]:15s} | tool={ds.ev_tool[on_i]:25s} | env={ds.ep_env[ei]} | {'<9NEG' if ep_sc[ei] < m9_max else 'OK'}")

    # Save updated Tool Chaining OOF scores
    tc_old = np.load(UNIFIED_DIR / "tc_oof_scores.npz", allow_pickle=True)
    np.savez(
        UNIFIED_DIR / "tc_oof_scores.npz",
        episode_id=np.asarray(ds.ep_ids, dtype=object),
        y_ep=ds.y_ep,
        fold=ds.ep_fold,
        adjudicated=ds.ep_adjudicated,
        ep_score_poststep=ep_sc,
        row_score_poststep=s_fuse_gated,
        ep_score_ungated=ds.agg_episode(s_fuse_raw, mode="max"),
        ep_score_preresult=tc_old["ep_score_preresult"],
        row_score_preresult=tc_old["row_score_preresult"],
    )
    print(f"\nSaved updated tc_oof_scores.npz in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
