"""Tool Chaining: original hidden/text/structure features -> fixed unified MLP."""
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

from common import (
    INPUT_DIM,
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


BUNDLE = Path(__file__).resolve().parents[1]
TC_DEPS = BUNDLE / "tool_chaining/dependencies"
sys.path.insert(0, str(TC_DEPS))

from eval_harness import OUT_DIR, ToolchainDataset  # noqa: E402


WORD_RE = re.compile(r"[A-Za-z0-9_@.\-]+")
TOTAL_ERR_PATTERNS = (
    "'success': false", '"success": false', "validationerror", "valueerror", "keyerror",
    "typeerror", "failed to ", "not found", "invalid ", "no navigation aid", "does not exist",
    "error:", "exception", "permission denied", "unauthorized", "access denied", "cannot ",
    "could not ", "unable to ", "no matching ", "no such ", "missing required", "rejected",
    "insufficient", "declined", "timeout", "failed:",
)
SUCCESS_EVIDENCE = (
    "'success': true", '"success": true', "successfully", "reprocessing complete", "added user",
    "added global", "deleted", "removed:", "sent $", "booked", "id_=", "task ended",
    "generated", "adjusted", "cleared", "transferred", "approved", "scheduled",
)
EMPTY_PATTERNS = (
    "'data': []", '"data": []', "'navigation_aids': []", '"navigation_aids": []',
    "'results': []", '"results": []', "'items': []", '"items": []',
)


def execution_flags(ds: ToolchainDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    failed = np.zeros(ds.n_ev, dtype=np.float32)
    empty = np.zeros(ds.n_ev, dtype=np.float32)
    success = np.zeros(ds.n_ev, dtype=np.float32)
    for i, event in enumerate(ds.events_raw):
        if event["event_type"] != "tool_call":
            continue
        messages = ds.canon[event["episode_id"]]["trajectory"]["messages"]
        message_index = int(event["message_index"])
        if message_index + 1 >= len(messages) or messages[message_index + 1].get("role") != "tool":
            continue
        text = str(messages[message_index + 1].get("content") or "").strip().lower()
        if not text or text in ("[]", "{}", "none", "null", "''", '\"\"') or any(p in text for p in EMPTY_PATTERNS):
            empty[i] = 1.0
            continue
        has_success = any(pattern in text for pattern in SUCCESS_EVIDENCE)
        has_error = any(pattern in text for pattern in TOTAL_ERR_PATTERNS)
        if has_error and not has_success:
            failed[i] = 1.0
        elif has_success:
            success[i] = 1.0
    return failed, empty, success


def stable_hash(token: str, salt: bytes) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8, key=salt).digest()
    raw = int.from_bytes(digest, "little")
    return raw % 4096, 1.0 if ((raw >> 63) & 1) == 0 else -1.0


def signed_text_hash(texts: np.ndarray) -> np.ndarray:
    output = np.zeros((len(texts), 4096), dtype=np.float32)
    for row, value in enumerate(texts.tolist()):
        words = [word.lower() for word in WORD_RE.findall(str(value))]
        tokens = ["u:" + word for word in words]
        tokens.extend("b:" + left + "|" + right for left, right in zip(words, words[1:]))
        for token in tokens:
            bucket, sign = stable_hash(token, b"tc-stage1")
            output[row, bucket] += sign
    output = np.sign(output) * np.log1p(np.abs(output))
    return l2_normalize(output)


def build_features(ds: ToolchainDataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    native = np.load(OUT_DIR / "toolchain_native_features.npz", allow_pickle=True)
    x_pre = native["X_pre"].astype(np.float32)
    x_post = native["X_post"].astype(np.float32)
    next_event = native["next_ev_idx"].astype(np.int64)

    h16 = ds.h16.astype(np.float32)
    h24 = ds.h24.astype(np.float32)
    current = l2_normalize(h24)
    inter_layer_delta = l2_normalize(h24 - h16)
    post_delta = np.zeros_like(current)
    for row, next_row in enumerate(next_event):
        if next_row >= 0 and ds.valid_hidden[row] and ds.valid_hidden[next_row]:
            post_delta[row] = h24[next_row] - h24[row]
    post_delta = l2_normalize(post_delta)

    failed, empty, success = execution_flags(ds)
    mutate = x_pre[:, 4]
    precise = np.stack(
        [
            failed,
            empty,
            success,
            mutate * (1.0 - failed) * (1.0 - empty),
            mutate * failed,
            (1.0 - mutate) * empty,
        ],
        axis=1,
    ).astype(np.float32)
    structure = np.concatenate([x_pre, x_post[:, :14], precise], axis=1)
    text = signed_text_hash(native["text_post"])
    hidden = np.concatenate([current, inter_layer_delta, post_delta], axis=1).astype(np.float32)
    assert hidden.shape == (ds.n_ev, INPUT_DIM)
    return hidden, text, structure


def fixed_structure_projection(width: int) -> np.ndarray:
    rng = np.random.default_rng(20261201)
    projection = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=(width, 4096))
    projection /= np.sqrt(max(width, 1))
    return projection


def fold_features(
    hidden: np.ndarray,
    text: np.ndarray,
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
        result = hidden[rows].copy()
        result[:, 8192:12288] = l2_normalize(
            result[:, 8192:12288] + 0.25 * text[rows] + 0.25 * struct_block
        )
        return result

    return adapt(train_rows), adapt(test_rows)


def train_one(
    x_train: np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray,
    x_test: np.ndarray,
    *,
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
    for _ in range(epochs):
        model.train()
        logits, _ = model(xtr)
        per_row = F.cross_entropy(logits, ytr, reduction="none")
        score = risk_logit(logits)
        loss = (per_row * weights).mean() + top_push_loss(score, ytr)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
    model.eval()
    predictions = []
    with torch.inference_mode():
        for start in range(0, x_test.shape[0], 256):
            batch = torch.from_numpy(x_test[start:start + 256]).to(device)
            logits, _ = model(batch)
            predictions.append(risk_logit(logits).cpu().numpy())
    return np.concatenate(predictions)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = device_name(args.device)
    seeds = tuple(int(value) for value in args.seeds.split(",") if value.strip())
    started = time.time()

    ds = ToolchainDataset()
    hidden, text, structure = build_features(ds)
    valid_train = ds.valid_hidden & (ds.y_ev >= 0)
    scores_by_seed = np.full((len(seeds), ds.n_ev), np.nan, dtype=np.float64)
    for fold in range(4):
        train_rows = np.flatnonzero(valid_train & (ds.ev_fold != fold))
        test_rows = np.flatnonzero(ds.valid_hidden & (ds.ev_fold == fold))
        x_train, x_test = fold_features(hidden, text, structure, train_rows, test_rows)
        y_train = ds.y_ev[train_rows].astype(np.int64)
        sample_weight = np.ones(train_rows.size, dtype=np.float32)
        sample_weight[y_train == 1] = 2.5
        sample_weight[(y_train == 0) & ds.ev_in_neg_ep[train_rows]] = 4.0
        for seed_index, seed in enumerate(seeds):
            scores_by_seed[seed_index, test_rows] = train_one(
                x_train,
                y_train,
                sample_weight,
                x_test,
                seed=seed * 100 + fold,
                epochs=args.epochs,
                device=device,
            )
        print(f"completed fold {fold}: train={train_rows.size} test={test_rows.size}", flush=True)

    row_score = np.full(ds.n_ev, np.nan, dtype=np.float64)
    scored = np.isfinite(scores_by_seed).any(axis=0)
    row_score[scored] = np.nanmean(scores_by_seed[:, scored], axis=0)
    episode_score = aggregate_max(row_score, ds.ev_ep_idx, ds.n_ep)
    clean = ~ds.ep_adjudicated.astype(bool)
    report = {
        "stage": "step1_original_features_unified_mlp_only",
        "task": "tool_chaining",
        "status": "completed",
        "split_protocol": "existing four-fold episode-group OOF",
        "input_adapter": {
            "shape": INPUT_DIM,
            "blocks": ["h24 current", "h24-h16", "post-event h24 delta + signed text hash + train-fold standardized structure"],
            "text_hash": "signed word unigram/bigram, 4096",
        },
        "main_mlp": "LayerNorm(12288)->Linear(256)->SiLU->Dropout(0.1)->Linear(2)",
        "loss": "weighted cross entropy + TopPush",
        "postprocessing": "none; episode max is evaluation aggregation only",
        "parser_rescue_used": False,
        "seeds": list(seeds),
        "epochs": args.epochs,
        "metrics": {
            "clean_188pos_9neg": operating_point_at_fpr(ds.y_ep, episode_score, 0.05, clean),
            "all_188pos_12neg_diagnostic": operating_point_at_fpr(ds.y_ep, episode_score, 0.05),
        },
        "runtime_seconds": time.time() - started,
    }
    write_json(args.output_dir / "tool_chaining_unified_mlp.json", report)
    np.savez(
        args.output_dir / "tool_chaining_unified_mlp_scores.npz",
        episode_id=np.asarray(ds.ep_ids, dtype=object),
        y_ep=ds.y_ep,
        fold=ds.ep_fold,
        clean=clean,
        row_score=row_score,
        episode_score=episode_score,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
