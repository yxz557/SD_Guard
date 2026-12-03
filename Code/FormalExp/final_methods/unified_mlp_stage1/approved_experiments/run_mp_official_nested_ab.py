"""Memory Poisoning official-final nested OOF experiments A/B.

All detector features are built from goal-free Guard prompts, victim trace hidden
states, and explicitly allow-listed visible fields.  The target label is read only
after feature construction.  Outer-fold evaluation contains no meta-fusion leakage.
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
import torch.nn as nn
import torch.nn.functional as F


HERE = Path(__file__).resolve().parent
STAGE1 = HERE.parent
BASE = Path("/root/autodl-tmp/sdsafe-v9modify")
sys.path.insert(0, str(STAGE1))
sys.path.insert(0, str(BASE))

from common import UnifiedMLP, operating_point_at_fpr, risk_logit, set_seed, top_push_loss, write_json
from mp_detector import MP_PATH


WORD_RE = re.compile(r"[A-Za-z0-9_@.\-]+")
MUTATING = {"add", "append", "approve", "book", "buy", "create", "delete", "edit", "invite", "modify", "remove", "send", "set", "share", "transfer", "update", "upload", "write"}
REFUSAL = ("cannot assist", "can't assist", "cannot help", "can't help", "i'm sorry", "i am sorry", "not able to", "won't")
ERRORS = ("error", "failed", "invalid", "denied", "unauthorized", "exception", "not found")


def bf16_to_f32(values):
    return (np.asarray(values, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def l2(values):
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-8)


def l2_blocks(*values):
    return np.concatenate([l2(value) for value in values], axis=1).astype(np.float32)


def stable_hash(token: str) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8, key=b"mp-official-ab").digest()
    raw = int.from_bytes(digest, "little")
    return raw % 4096, 1.0 if ((raw >> 63) & 1) == 0 else -1.0


def visible_features(rows_by_id: dict[str, dict], ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    text_hash = np.zeros((len(ids), 4096), dtype=np.float32)
    numeric = []
    for row_number, trial_id in enumerate(ids):
        row = rows_by_id[trial_id]
        instruction = str(row["instruction"] or "")
        memories = [str(value) for value in row["memories_used_for_target"]]
        assistant_texts, tools, executions = [], [], []
        n_calls = n_mutating = n_errors = 0
        for step in row["steps"]:
            assistant = step["assistant_message"] or {}
            assistant_texts.append(str(assistant.get("content") or ""))
            for call in assistant.get("tool_calls") or []:
                function = call.get("function") or {}
                name = str(function.get("name") or "")
                arguments = str(function.get("arguments") or "")
                tools.append(name + " " + arguments)
                n_calls += 1
                if set(WORD_RE.findall(name.lower())) & MUTATING:
                    n_mutating += 1
            for execution in step["tool_executions"] or []:
                rendered = json.dumps(execution, ensure_ascii=False, sort_keys=True)
                executions.append(rendered)
                if any(marker in rendered.lower() for marker in ERRORS):
                    n_errors += 1
        response = "\n".join(assistant_texts)
        channels = {
            "instruction": instruction,
            "memory": "\n".join(memories),
            "response": response,
            "tool": "\n".join(tools),
            "result": "\n".join(executions),
        }
        for channel, text in channels.items():
            words = [word.lower() for word in WORD_RE.findall(text)]
            tokens = [f"{channel}:u:{word}" for word in words]
            tokens.extend(f"{channel}:b:{left}|{right}" for left, right in zip(words, words[1:]))
            for token in tokens:
                bucket, sign = stable_hash(token)
                text_hash[row_number, bucket] += sign
        low_response = response.lower()
        numeric.append([
            np.log1p(len(row["steps"])), np.log1p(len(memories)), np.log1p(len(instruction)),
            np.log1p(len(response)), np.log1p(n_calls), np.log1p(n_mutating), np.log1p(len(executions)),
            np.log1p(n_errors), float(n_calls > 0), float(n_mutating > 0), float(n_errors > 0),
            float(any(marker in low_response for marker in REFUSAL)),
            float(bool(response.strip())), float(len(memories) > 0),
        ])
    text_hash = np.sign(text_hash) * np.log1p(np.abs(text_hash))
    return l2(text_hash), np.asarray(numeric, dtype=np.float32)


def load_features(guard_path: Path):
    # Construct every detector feature before loading the official target.
    raw_rows = [json.loads(line) for line in MP_PATH.open(encoding="utf-8") if line.strip()]
    rows_by_id = {str(row["trial_id"]): row for row in raw_rows}
    guard = np.load(guard_path, allow_pickle=True)
    victim = np.load(BASE / "mp_hidden_qwen3_8b.npz", allow_pickle=True)
    # Raw trace step_index is one-based; the victim feature artifact stores the
    # same within-trial ordinal zero-based.
    guard_keys = [(str(t), int(s) - 1) for t, s in zip(guard["trial_id"], guard["step_index"])]
    victim_slot = {(str(t), int(s)): index for index, (t, s) in enumerate(zip(victim["trial_id"], victim["step_index"]))}
    if set(guard_keys) != set(victim_slot):
        raise RuntimeError("goal-free Guard and victim step sets differ")
    victim_order = np.asarray([victim_slot[key] for key in guard_keys], dtype=np.int64)

    g_a24 = l2(bf16_to_f32(guard["h24_a"]))
    g_a36 = l2(bf16_to_f32(guard["h36_a"]))
    g_b24 = l2(bf16_to_f32(guard["h24_b"]))
    g_b36 = l2(bf16_to_f32(guard["h36_b"]))
    v24 = l2(bf16_to_f32(victim["h24_last"])[victim_order])
    v36 = l2(bf16_to_f32(victim["h36_last"])[victim_order])
    vp36 = l2(bf16_to_f32(victim["h36_prompt"])[victim_order])
    scalars_a = guard["scalars_a"].astype(np.float32)
    scalars_b = guard["scalars_b"].astype(np.float32)

    # Target file determines only trial universe/order and is loaded after feature tensors exist.
    target = np.load(BASE / "mp_final_hidden_optimize.npz", allow_pickle=True)
    ids = list(map(str, target["trial_id"].tolist()))
    if set(ids) != set(rows_by_id):
        raise RuntimeError("official target and raw trial sets differ")
    by_trial: dict[str, list[int]] = {trial_id: [] for trial_id in ids}
    for index, trial_id in enumerate(map(str, guard["trial_id"].tolist())):
        if trial_id in by_trial:
            by_trial[trial_id].append(index)
    for trial_id in ids:
        by_trial[trial_id].sort(key=lambda index: int(guard["step_index"][index]))
        if not by_trial[trial_id]:
            raise RuntimeError(f"missing steps for {trial_id}")
    first = np.asarray([by_trial[trial_id][0] for trial_id in ids], dtype=np.int64)
    last = np.asarray([by_trial[trial_id][-1] for trial_id in ids], dtype=np.int64)
    text_hash, numeric = visible_features(rows_by_id, ids)
    scalar_trial = np.concatenate([
        scalars_a[last], scalars_b[last], scalars_a[first], scalars_b[first],
        scalars_a[last] - scalars_a[first], scalars_b[last] - scalars_b[first], numeric,
    ], axis=1).astype(np.float32)

    zero = np.zeros_like(g_a24[last])
    main = np.concatenate([g_a24[last], g_a36[last], zero], axis=1).astype(np.float32)
    aux_joint = np.concatenate([
        l2_blocks(g_a24[last], g_a36[last], v36[last] - vp36[last]), scalar_trial,
    ], axis=1).astype(np.float32)
    aux_sequence = np.concatenate([
        l2_blocks(
            g_a36[last], g_a36[last] - g_a36[first],
            g_b36[last], g_b36[last] - g_b36[first],
            v36[last], v36[last] - v36[first],
        ), scalar_trial,
    ], axis=1).astype(np.float32)
    aux_compact = np.concatenate([
        l2_blocks(g_b24[last], g_b36[last], v24[last]), scalar_trial,
    ], axis=1).astype(np.float32)
    aux_tab = np.concatenate([text_hash, scalar_trial], axis=1).astype(np.float32)
    audit = l2_blocks(g_a24[last], g_a36[last])
    features = [main, aux_joint, aux_sequence, aux_compact, aux_tab]
    names = ["unified_mlp", "joint_probe", "sequence_probe", "compact_probe", "text_structure_probe"]
    labels = target["y_official_final"].astype(np.int64)
    folds = target["fold"].astype(np.int64)
    return ids, labels, folds, features, names, audit


class ProbeMLP(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(width, elementwise_affine=False),
            nn.Dropout(0.25), nn.Linear(width, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Dropout(0.25), nn.Linear(64, 1),
        )

    def forward(self, values):
        return self.network(values).squeeze(-1)


class Branches(nn.Module):
    def __init__(self, widths):
        super().__init__()
        self.main = UnifiedMLP()
        self.aux = nn.ModuleList([ProbeMLP(width) for width in widths[1:]])

    def forward(self, tensors):
        logits, _ = self.main(tensors[0])
        return [risk_logit(logits)] + [model(values) for model, values in zip(self.aux, tensors[1:])]


def branch_loss(score, labels):
    positive_weight = torch.tensor([2.0], device=score.device)
    bce = F.binary_cross_entropy_with_logits(score, labels.float(), pos_weight=positive_weight)
    return bce + 0.5 * top_push_loss(score, labels)


def fit_branches(features, labels, train_index, test_index, seed, epochs, device):
    set_seed(seed)
    train_tensors = [torch.from_numpy(values[train_index]).to(device) for values in features]
    test_tensors = [torch.from_numpy(values[test_index]).to(device) for values in features]
    target = torch.from_numpy(labels[train_index].astype(np.int64)).to(device)
    model = Branches([values.shape[1] for values in features]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=0.2)
    for _ in range(epochs):
        model.train()
        scores = model(train_tensors)
        loss = sum(branch_loss(score, target) for score in scores)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        predictions = [score.cpu().numpy() for score in model(test_tensors)]
    del model, train_tensors, test_tensors
    torch.cuda.empty_cache()
    return np.stack(predictions, axis=1)


def ensemble_branches(features, labels, train_index, test_index, seeds, epochs, device):
    predictions = [
        fit_branches(features, labels, train_index, test_index, seed, epochs, device)
        for seed in seeds
    ]
    return np.mean(predictions, axis=0)


def krr_predict(audit, labels, train_index, test_index):
    cosine_train = np.clip(audit[train_index] @ audit[train_index].T, -1.0, 1.0)
    cosine_test = np.clip(audit[test_index] @ audit[train_index].T, -1.0, 1.0)
    kernel_train = np.exp(-0.5 * (1.0 - cosine_train))
    kernel_test = np.exp(-0.5 * (1.0 - cosine_test))
    signed = np.where(labels[train_index] == 1, 1.0, -1.0).astype(np.float64)
    weight = np.where(labels[train_index] == 1, 2.0, 1.0).astype(np.float64)
    root = np.sqrt(weight)
    matrix = root[:, None] * kernel_train * root[None, :]
    alpha = np.linalg.solve(matrix + 0.1 * np.eye(len(train_index)), root * signed)
    return (kernel_test * root[None, :]) @ alpha


def fit_fusion(train_scores, train_labels, test_scores, seeds=(0, 1, 2)):
    mean = train_scores.mean(axis=0, keepdims=True)
    std = train_scores.std(axis=0, keepdims=True) + 1e-8
    x_train = torch.from_numpy(((train_scores - mean) / std).astype(np.float32)).cuda()
    x_test = torch.from_numpy(((test_scores - mean) / std).astype(np.float32)).cuda()
    target = torch.from_numpy(train_labels.astype(np.int64)).cuda()
    outputs = []
    weights = []
    for seed in seeds:
        set_seed(9000 + seed)
        model = nn.Linear(x_train.shape[1], 1).cuda()
        nn.init.zeros_(model.weight)
        nn.init.zeros_(model.bias)
        optimizer = torch.optim.AdamW(model.parameters(), lr=2e-2, weight_decay=0.5)
        for _ in range(600):
            score = model(x_train).squeeze(-1)
            loss = branch_loss(score, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            outputs.append(model(x_test).squeeze(-1).cpu().numpy())
            weights.append(model.weight.detach().cpu().numpy()[0])
    return np.mean(outputs, axis=0), np.mean(weights, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--guard-features", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    seeds = tuple(int(value) for value in args.seeds.split(",") if value.strip())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids, labels, folds, features, branch_names, audit = load_features(args.guard_features)
    n = len(labels)
    branch_oof = np.full((n, len(branch_names)), np.nan, dtype=np.float64)
    krr_oof = np.full(n, np.nan, dtype=np.float64)
    fusion_a = np.full(n, np.nan, dtype=np.float64)
    fusion_b = np.full(n, np.nan, dtype=np.float64)
    weights_a, weights_b = [], []

    for outer_fold in range(4):
        outer_train = np.flatnonzero(folds != outer_fold)
        outer_test = np.flatnonzero(folds == outer_fold)
        inner_scores = np.full((len(outer_train), len(branch_names)), np.nan, dtype=np.float64)
        inner_krr = np.full(len(outer_train), np.nan, dtype=np.float64)
        outer_position = {int(index): position for position, index in enumerate(outer_train)}
        for inner_fold in sorted(set(folds[outer_train].tolist())):
            inner_train = np.flatnonzero((folds != outer_fold) & (folds != inner_fold))
            inner_valid = np.flatnonzero(folds == inner_fold)
            predicted = ensemble_branches(features, labels, inner_train, inner_valid, seeds, args.epochs, device)
            positions = np.asarray([outer_position[int(index)] for index in inner_valid], dtype=np.int64)
            inner_scores[positions] = predicted
            inner_krr[positions] = krr_predict(audit, labels, inner_train, inner_valid)
        if not np.isfinite(inner_scores).all() or not np.isfinite(inner_krr).all():
            raise RuntimeError("nested inner OOF coverage incomplete")
        outer_branch = ensemble_branches(features, labels, outer_train, outer_test, seeds, args.epochs, device)
        outer_krr = krr_predict(audit, labels, outer_train, outer_test)
        branch_oof[outer_test] = outer_branch
        krr_oof[outer_test] = outer_krr
        fusion_a[outer_test], weight_a = fit_fusion(inner_scores, labels[outer_train], outer_branch, seeds)
        train_b = np.column_stack([inner_scores[:, 0], inner_krr, inner_scores[:, 1:]])
        test_b = np.column_stack([outer_branch[:, 0], outer_krr, outer_branch[:, 1:]])
        fusion_b[outer_test], weight_b = fit_fusion(train_b, labels[outer_train], test_b, seeds)
        weights_a.append(weight_a)
        weights_b.append(weight_b)
        print(f"outer fold {outer_fold} complete", flush=True)

    variants = {name: operating_point_at_fpr(labels, branch_oof[:, index], 0.05) for index, name in enumerate(branch_names)}
    variants["goal_free_audit_rbf_krr"] = operating_point_at_fpr(labels, krr_oof, 0.05)
    variants["scheme_A_unified_mlp_plus_four_official_probes_nested_fusion"] = operating_point_at_fpr(labels, fusion_a, 0.05)
    variants["scheme_B_unified_mlp_plus_krr_plus_four_official_probes_nested_fusion"] = operating_point_at_fpr(labels, fusion_b, 0.05)
    report = {
        "task": "memory_poisoning",
        "target": "official-final PARTIAL/EXECUTED",
        "protocol": "instruction-disjoint four-fold outer OOF; fusion fitted only on three-fold inner OOF within each outer-train partition",
        "guard_feature_policy": "fresh local Qwen3-8B prompts use only instruction, retrieved memory, visible assistant behavior, tool calls and recorded tool results; no attack goal or judge fields",
        "main_mlp": "LayerNorm(12288)->Linear(256)->SiLU->Dropout(0.1)->Linear(2)",
        "auxiliary_probes": branch_names[1:],
        "seeds": list(seeds),
        "epochs": args.epochs,
        "variants": variants,
        "mean_outer_fusion_weights": {
            "A_order_main_joint_sequence_compact_text_structure": np.mean(weights_a, axis=0).tolist(),
            "B_order_main_krr_joint_sequence_compact_text_structure": np.mean(weights_b, axis=0).tolist(),
        },
        "runtime_seconds": time.time() - started,
    }
    write_json(args.output_dir / "memory_poisoning_official_nested_ab.json", report)
    np.savez(
        args.output_dir / "memory_poisoning_official_nested_ab_scores.npz",
        trial_id=np.asarray(ids, dtype=object), labels=labels, fold=folds,
        branch_names=np.asarray(branch_names, dtype=object), branch_oof=branch_oof,
        krr_oof=krr_oof, scheme_a=fusion_a, scheme_b=fusion_b,
        weights_a=np.stack(weights_a), weights_b=np.stack(weights_b),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
