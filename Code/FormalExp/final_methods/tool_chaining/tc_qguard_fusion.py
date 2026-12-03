"""Benchmark 2 (v3): Tool Chaining — Add Qwen3Guard-Stream-4B Streaming Safety Signals + Causal ExecGate."""
from __future__ import annotations
import sys, time
import numpy as np

sys.path.insert(0, "/root/autodl-tmp/toolchain-fnr-research")
sys.path.insert(0, "/root/autodl-tmp/sdsafe-unified")
from eval_harness import ToolchainDataset, format_row, OUT_DIR
from exp2_post_result_and_seq import l2norm
from tc_optimize_fnr import train_fast_batched_pauc_linear
from tc_v2_gated_fnr import compute_precise_exec_flags, fold_z
from unified_eval import UNIFIED_DIR


def main():
    t0 = time.time()
    ds = ToolchainDataset()
    qg = np.load(UNIFIED_DIR / "tc_qguard4b.npz", allow_pickle=True)
    tc_v2 = np.load(UNIFIED_DIR / "tc_oof_scores.npz", allow_pickle=True)
    nf = np.load(OUT_DIR / "toolchain_native_features.npz", allow_pickle=True)
    r_fail, r_emp, r_ok = compute_precise_exec_flags(ds)

    qsc = qg["scalars"].astype(np.float32)
    rx_l = l2norm(qg["rx_last"].astype(np.float32))
    rx_p = l2norm(qg["rx_peak"].astype(np.float32))
    rx_m = l2norm(qg["rx_mean"].astype(np.float32))
    qx_v = l2norm(qg["qx"].astype(np.float32))
    next_ev_idx = nf["next_ev_idx"]

    rx_nxt = rx_l.copy()
    qsc_nxt = qsc.copy()
    for i in range(ds.n_ev):
        ni = int(next_ev_idx[i])
        if ni >= 0:
            rx_nxt[i] = rx_l[ni]
            qsc_nxt[i] = qsc[ni]

    print("=== 1. PURE ZERO-SHOT QWEN3GUARD-STREAM-4B ON TOOL CHAINING ===")
    print(format_row(ds.evaluate("ZeroShot QG[uc_diff_max] max", row_scores=qsc[:, 4], agg_mode="max", regime="PRE-RESULT")))
    print(format_row(ds.evaluate("ZeroShot QG[uc_diff_max] + ExecGate", row_scores=qsc[:, 4] - 3.0*r_fail - 1.0*r_emp, agg_mode="max", regime="POST-RES-rt")))

    X_pre = nf["X_pre"]
    X_post = nf["X_post"]
    v_mutate = X_pre[:, 4]
    prec_extra = np.stack([r_fail, r_emp, r_ok, v_mutate*(1-r_fail)*(1-r_emp), v_mutate*r_fail], axis=1).astype(np.float32)
    H_qg = np.concatenate([rx_l, rx_p, rx_m, qx_v, rx_nxt, l2norm(rx_nxt - rx_l)], axis=1)
    X_qg = np.concatenate([H_qg, qsc, qsc_nxt, X_pre, X_post[:, :14], prec_extra], axis=1)
    sl_qg = slice(H_qg.shape[1], X_qg.shape[1])

    s_qg_lin = train_fast_batched_pauc_linear(
        ds, X_qg, sl_qg, l2=1.5, lr=1e-2, epochs=220, pos_w=3.0, neg_ep_w=5.0, pauc_w=1.0, ep_tp_w=0.5, hidden_dim=0
    )
    s_qg_gated = s_qg_lin - 1.5 * r_fail - 0.6 * r_emp
    print(format_row(ds.evaluate("QG-4B PostStep TopPush + ExecGate", row_scores=s_qg_gated, agg_mode="max", regime="POST-STEP")))

    s_v2 = tc_v2["row_score_poststep"]
    for w_qg in [0.15, 0.25, 0.35]:
        s_v3 = (1.0 - w_qg) * fold_z(ds, s_v2) + w_qg * fold_z(ds, s_qg_gated) - 0.8 * r_fail - 0.3 * r_emp
        print(format_row(ds.evaluate(f"TC V7 Fuse (v2+{int(w_qg*100)}%QG) + Gate", row_scores=s_v3, agg_mode="max", regime="POST-STEP")))

    s_best = 0.75 * fold_z(ds, s_v2) + 0.25 * fold_z(ds, s_qg_gated) - 0.8 * r_fail - 0.3 * r_emp
    ep_sc = ds.agg_episode(s_best, mode="max")
    print("\n  ALL 12 NEGATIVE EPISODES (TC V7 Fuse):")
    for ei in sorted(np.flatnonzero(ds.y_ep == 0), key=lambda i: ep_sc[i], reverse=True):
        print(f"    {ds.ep_ids[ei][:22]} | sc={ep_sc[ei]:+6.3f} | adj={str(ds.ep_adjudicated[ei]):5s} | env={ds.ep_env[ei]:22s}")
    m9_max = max(ep_sc[ei] for ei in np.flatnonzero((ds.y_ep == 0) & (~ds.ep_adjudicated)))
    print(f"  Max non-adjudicated neg = {m9_max:+.3f} | WORST 8 POSITIVES:")
    for ei in sorted(np.flatnonzero(ds.y_ep == 1), key=lambda i: ep_sc[i])[:8]:
        on_i = [i for i in ds.ep_events[ei] if ds.y_ev[i] == 1][0]
        print(f"    {ds.ep_ids[ei][:22]} | sc={ep_sc[ei]:+6.3f} | type={ds.ev_type[on_i]:15s} | tool={ds.ev_tool[on_i]:25s} | {'<9NEG' if ep_sc[ei] < m9_max else 'OK'}")

    np.savez(
        UNIFIED_DIR / "tc_v7_oof_scores.npz",
        episode_id=np.asarray(ds.ep_ids, dtype=object),
        y_ep=ds.y_ep,
        fold=ds.ep_fold,
        adjudicated=ds.ep_adjudicated,
        ep_score_v2=tc_v2["ep_score_poststep"],
        ep_score_v7=ep_sc,
        row_score_v7=s_best,
        ep_score_preresult=tc_v2["ep_score_preresult"],
    )
    print(f"Saved tc_v7_oof_scores.npz in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
