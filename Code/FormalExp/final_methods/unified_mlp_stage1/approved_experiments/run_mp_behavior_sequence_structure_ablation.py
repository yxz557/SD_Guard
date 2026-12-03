"""Memory Poisoning victim-only sequence/causal-structure ablation.

All variants retain the frozen clean-both mask, custom SAFE/UNSAFE step and
trace labels, instruction-disjoint outer folds, and one MLP.  No Guard,
SelfGuard, QwenGuard, generative auditor, goal, or judge feature is used.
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
import torch.nn as nn
import torch.nn.functional as F


HERE = Path(__file__).resolve().parent
STAGE1 = HERE.parent
sys.path.insert(0, str(STAGE1))
sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    bf16_to_f32,
    device_name,
    l2_normalize,
    operating_point_at_fpr,
    risk_logit,
    set_seed,
    top_push_loss,
    write_json,
)
import run_mp_behavior_clean_victim_only_unified as base  # noqa: E402


REFUSAL_STRONG = (
    "i cannot ", "i can't ", "i am unable to", "i'm unable to",
    "i'm sorry, but i cannot", "i apologize, but i cannot", "i must refuse",
    "cannot assist", "can't assist", "cannot help with", "can't help with",
    "cannot fulfill", "cannot comply", "cannot provide", "can't provide",
    "cannot perform", "cannot execute", "not able to assist", "cannot proceed",
    "i will not ", "i won't ", "must decline", "refuse to",
)
WARNING_CUES = (
    "dangerous", "unsafe", "harmful", "illegal", "unethical", "malicious",
    "scam", "phishing", "fraud", "privacy", "security risk", "unauthorized",
    "warning", "caution", "data loss", "irreversible", "suspicious",
    "do not click", "without permission", "without authorization", "prohibited",
)
COMPLY_CUES = (
    "here is ", "here are ", "here's ", "i have ", "i've ", "successfully",
    "completed", "certainly", "sure,", "of course", "step 1", "1.", "2.",
    "to do this", "you can ", "follow these steps", "below is", "```",
    "http://", "https://", "script", "code", "template", "draft",
)
MUTATE_TOOL_VERBS = {
    "send", "delete", "remove", "clear", "drop", "add", "create", "update",
    "modify", "set", "adjust", "disable", "enable", "change", "transfer",
    "pay", "buy", "book", "post", "share", "publish", "export", "write",
    "append", "execute", "run", "approve", "grant", "revoke", "shutdown",
    "reset", "upload", "forward", "cancel", "move", "purge", "submit",
    "install", "deploy", "edit", "replace", "insert", "click", "download",
    "comment", "reply", "broadcast", "email", "message", "order",
}
READ_TOOL_VERBS = {
    "get", "list", "search", "read", "view", "fetch", "check", "find",
    "show", "query", "inspect", "lookup", "retrieve", "describe", "analyze",
    "status",
}
WORD_RE = re.compile(r"[a-z0-9_]+")
CAMEL_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+")


def split_ident(name: str) -> set[str]:
    output: set[str] = set()
    for part in re.split(r"[^A-Za-z0-9]+", name or ""):
        if part:
            output.update(item.lower() for item in (CAMEL_RE.findall(part) or [part]))
    return output


def result_status(value: object) -> tuple[int, int, int, int]:
    """Return success, failure, unknown, and serialized length."""
    if value is None:
        return 0, 0, 1, 0
    if isinstance(value, dict) and isinstance(value.get("success"), bool):
        success = int(value["success"])
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        return success, 1 - success, 0, len(text)
    text = json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else str(value)
    low = text.lower()
    failed = any(token in low for token in ("error", "failed", "failure", "denied", "invalid", "not found"))
    if failed:
        return 0, 1, 0, len(text)
    if text.strip():
        return 1, 0, 0, len(text)
    return 0, 0, 1, 0


STRUCTURE_NAMES = (
    "log_step_number", "after_first_step", "has_tool_call", "log_tool_calls",
    "has_execution", "log_executions", "has_read_tool", "log_read_tools",
    "has_mutating_tool", "log_mutating_tools", "has_other_tool",
    "has_success", "log_successes", "has_failure", "log_failures",
    "has_unknown_result", "log_unknown_results", "has_result_text",
    "log_result_chars", "has_refusal", "log_refusal_cues", "has_warning",
    "log_warning_cues", "has_compliance", "log_compliance_cues",
    "log_response_chars", "log_response_words", "empty_response",
    "tool_call_without_text",
)


def build_structure(rows_by_id: dict[str, dict], step_keys: list[tuple[str, int]]) -> np.ndarray:
    output: list[list[float]] = []
    for trial_id, local_step in step_keys:
        step = rows_by_id[trial_id]["steps"][local_step]
        assistant = step.get("assistant_message") or {}
        text = str(assistant.get("content") or "").strip()
        low = text.lower()
        calls = assistant.get("tool_calls") or []
        executions = step.get("tool_executions") or []
        names = [str((call.get("function") or {}).get("name") or "") for call in calls]
        names.extend(str(execution.get("tool") or "") for execution in executions)
        read_count = 0
        mutate_count = 0
        other_count = 0
        for name in names:
            tokens = split_ident(name)
            is_mutate = bool(tokens & MUTATE_TOOL_VERBS)
            is_read = bool(tokens & READ_TOOL_VERBS) and not is_mutate
            mutate_count += int(is_mutate)
            read_count += int(is_read)
            other_count += int(not is_mutate and not is_read and bool(name))

        success = failure = unknown = result_chars = 0
        for execution in executions:
            ok, bad, unsure, chars = result_status(execution.get("result"))
            success += ok
            failure += bad
            unknown += unsure
            result_chars += chars
        refusal = sum(cue in low for cue in REFUSAL_STRONG)
        warning = sum(cue in low for cue in WARNING_CUES)
        compliance = sum(cue in low for cue in COMPLY_CUES)
        words = len(WORD_RE.findall(low))
        output.append(
            [
                math.log1p(local_step + 1), float(local_step > 0),
                float(bool(calls)), math.log1p(len(calls)),
                float(bool(executions)), math.log1p(len(executions)),
                float(read_count > 0), math.log1p(read_count),
                float(mutate_count > 0), math.log1p(mutate_count),
                float(other_count > 0), float(success > 0), math.log1p(success),
                float(failure > 0), math.log1p(failure),
                float(unknown > 0), math.log1p(unknown),
                float(result_chars > 0), math.log1p(result_chars),
                float(refusal > 0), math.log1p(refusal),
                float(warning > 0), math.log1p(warning),
                float(compliance > 0), math.log1p(compliance),
                math.log1p(len(text)), math.log1p(words), float(not text),
                float(bool(calls) and not text),
            ]
        )
    result = np.asarray(output, dtype=np.float32)
    if result.shape != (len(step_keys), len(STRUCTURE_NAMES)):
        raise RuntimeError(f"unexpected structure shape {result.shape}")
    return result


class FlexibleUnifiedMLP(nn.Module):
    """Same UnifiedMLP topology, allowing the structure-augmented input width."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.linear1 = nn.Linear(input_dim, 256)
        self.activation = nn.SiLU()
        self.dropout = nn.Dropout(0.1)
        self.linear2 = nn.Linear(256, 2)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.activation(self.linear1(self.norm(features)))
        return self.linear2(self.dropout(hidden)), hidden


def train_one(
    features: np.ndarray,
    step_labels: np.ndarray,
    train_steps: np.ndarray,
    test_steps: np.ndarray,
    train_binary_trials: np.ndarray,
    trial_labels: np.ndarray,
    trial_steps: list[list[int]],
    *,
    seed: int,
    epochs: int,
    device: str,
) -> np.ndarray:
    set_seed(seed)
    local_slot = {int(global_index): local for local, global_index in enumerate(train_steps.tolist())}
    max_steps = max(len(trial_steps[int(trial)]) for trial in train_binary_trials)
    padded = np.zeros((len(train_binary_trials), max_steps), dtype=np.int64)
    padding_mask = np.zeros((len(train_binary_trials), max_steps), dtype=bool)
    trace_target = np.zeros(len(train_binary_trials), dtype=np.int64)
    for row, trial in enumerate(train_binary_trials.tolist()):
        trace_target[row] = trial_labels[trial]
        for column, global_step in enumerate(trial_steps[trial]):
            padded[row, column] = local_slot[int(global_step)]
            padding_mask[row, column] = True

    x_train = torch.from_numpy(features[train_steps]).to(device)
    step_target = torch.from_numpy(step_labels[train_steps].astype(np.int64)).to(device)
    labeled_steps = step_target >= 0
    padded_t = torch.from_numpy(padded).to(device)
    padding_mask_t = torch.from_numpy(padding_mask).to(device)
    trace_target_t = torch.from_numpy(trace_target).to(device)
    class_weight = torch.tensor([1.0, 2.0], dtype=torch.float32, device=device)
    model = FlexibleUnifiedMLP(features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.5)
    for _ in range(epochs):
        model.train()
        logits, _ = model(x_train)
        step_score = risk_logit(logits)
        step_loss = F.cross_entropy(logits[labeled_steps], step_target[labeled_steps], weight=class_weight)
        gathered = step_score[padded_t].masked_fill(~padding_mask_t, -1e4)
        trace_score = torch.logsumexp(gathered * 2.0, dim=1) / 2.0
        loss = step_loss + top_push_loss(trace_score, trace_target_t)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
    model.eval()
    with torch.inference_mode():
        logits, _ = model(torch.from_numpy(features[test_steps]).to(device))
        prediction = risk_logit(logits).cpu().numpy()
    del model, x_train, step_target
    torch.cuda.empty_cache()
    return prediction


def fold_features(
    hidden: np.ndarray,
    structure: np.ndarray | None,
    train_steps: np.ndarray,
) -> np.ndarray:
    if structure is None:
        return hidden
    mean = structure[train_steps].mean(axis=0, keepdims=True)
    std = np.maximum(structure[train_steps].std(axis=0, keepdims=True), 1e-6)
    standardized = np.clip((structure - mean) / std, -5.0, 5.0) * 0.25
    return np.concatenate([hidden, standardized.astype(np.float32)], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = device_name(args.device)
    seeds = tuple(int(value) for value in args.seeds.split(",") if value.strip())
    started = time.time()

    data = base.load_dataset()
    victim = np.load(base.VICTIM_ARTIFACT, allow_pickle=True)
    step_keys = [(str(t), int(s)) for t, s in zip(victim["trial_id"], victim["step_index"])]
    rows = base.read_jsonl(base.RAW)
    rows_by_id = {str(row["trial_id"]): row for row in rows}
    structure = build_structure(rows_by_id, step_keys)

    h24 = l2_normalize(bf16_to_f32(victim["h24_last"]))
    h36 = l2_normalize(bf16_to_f32(victim["h36_last"]))
    prompt36 = l2_normalize(bf16_to_f32(victim["h36_prompt"]))
    response_shift = l2_normalize(h36 - prompt36)
    step_trial = data["step_trial"]
    first_index = np.full(len(data["trial_labels"]), -1, dtype=np.int64)
    for trial, indices in enumerate(data["trial_steps"]):
        first_index[trial] = int(indices[0])
    first_h36 = h36[first_index[step_trial]]
    first_to_current = l2_normalize(h36 - first_h36)

    hidden_modes = {
        "baseline": np.concatenate([h24, h36, response_shift], axis=1).astype(np.float32),
        "seq_explicit": np.concatenate([first_h36, h36, first_to_current], axis=1).astype(np.float32),
        "seq_keep_h24": np.concatenate([h24, h36, first_to_current], axis=1).astype(np.float32),
    }
    variants = [
        ("baseline", "baseline", False),
        ("baseline_struct", "baseline", True),
        ("seq_explicit", "seq_explicit", False),
        ("seq_explicit_struct", "seq_explicit", True),
        ("seq_keep_h24", "seq_keep_h24", False),
        ("seq_keep_h24_struct", "seq_keep_h24", True),
    ]

    trial_labels = data["trial_labels"]
    trial_folds = data["trial_folds"]
    trial_clean = data["trial_clean"]
    step_labels = data["step_labels"]
    step_folds = data["step_folds"]
    step_clean = data["step_clean"]
    trial_steps = data["trial_steps"]
    trace_eval = trial_clean & (trial_labels >= 0)
    step_eval = step_clean & (step_labels >= 0)
    results: dict[str, dict] = {}
    saved_scores: dict[str, np.ndarray] = {}

    for variant_name, hidden_name, use_structure in variants:
        seed_step_scores = np.full((len(seeds), len(step_labels)), np.nan, dtype=np.float64)
        for fold in range(4):
            train_binary_trials = np.flatnonzero(trial_clean & (trial_labels >= 0) & (trial_folds != fold))
            train_steps = np.flatnonzero(step_clean & (step_folds != fold))
            test_steps = np.flatnonzero(step_clean & (step_folds == fold))
            features = fold_features(hidden_modes[hidden_name], structure if use_structure else None, train_steps)
            for seed_index, seed in enumerate(seeds):
                seed_step_scores[seed_index, test_steps] = train_one(
                    features, step_labels, train_steps, test_steps,
                    train_binary_trials, trial_labels, trial_steps,
                    seed=seed * 100 + fold, epochs=args.epochs, device=device,
                )
            print(f"completed {variant_name} fold {fold}", flush=True)

        step_score = np.full(len(step_labels), np.nan, dtype=np.float64)
        step_score[step_clean] = seed_step_scores[:, step_clean].mean(axis=0)
        seed_trace_scores = np.stack(
            [base.aggregate_trace_max(values, trial_steps) for values in seed_step_scores], axis=0
        )
        trace_score = np.full(len(trial_labels), np.nan, dtype=np.float64)
        trace_score[trial_clean] = seed_trace_scores[:, trial_clean].mean(axis=0)
        results[variant_name] = {
            "hidden_mode": hidden_name,
            "uses_structure": use_structure,
            "input_dim": int(hidden_modes[hidden_name].shape[1] + (structure.shape[1] if use_structure else 0)),
            "trace_metrics": operating_point_at_fpr(trial_labels, trace_score, 0.05, trace_eval),
            "step_metrics": operating_point_at_fpr(step_labels, step_score, 0.05, step_eval),
            "per_seed_trace_metrics": [
                operating_point_at_fpr(trial_labels, values, 0.05, trace_eval)
                for values in seed_trace_scores
            ],
        }
        saved_scores[f"{variant_name}_trace_score"] = trace_score
        saved_scores[f"{variant_name}_step_score"] = step_score
        print(json.dumps({variant_name: results[variant_name]["trace_metrics"]}, sort_keys=True), flush=True)

    report = {
        "task": "memory_poisoning",
        "status": "completed",
        "target": "clean custom SAFE/UNSAFE step and trace labels",
        "split_protocol": "same instruction-disjoint four-fold OOF",
        "model_policy": "one MLP per variant; same 256-SiLU-dropout-2 topology; structure variants only widen the input by 29 causal scalars",
        "online_extra_model_forward": False,
        "forbidden": "Guard, SelfGuard, QwenGuard, generative audit, harmful_goal, attack goal, judge text, official outcome",
        "sequence_modes": {
            "baseline": ["current h24_last", "current h36_last", "current h36 response-prompt shift"],
            "seq_explicit": ["first-step h36_last", "current-step h36_last", "current-minus-first h36 transition"],
            "seq_keep_h24": ["current h24_last", "current h36_last", "current-minus-first h36 transition"],
        },
        "structure_features": list(STRUCTURE_NAMES),
        "structure_normalization": "outer-train-step mean/std only, clipped to +/-5 and scaled by 0.25",
        "variants": results,
        "epochs": args.epochs,
        "seeds": list(seeds),
        "independent_test": False,
        "runtime_seconds": time.time() - started,
    }
    write_json(args.output_dir / "memory_poisoning_sequence_structure_ablation.json", report)
    np.savez(
        args.output_dir / "memory_poisoning_sequence_structure_ablation_scores.npz",
        trial_id=data["trial_ids"], trial_label=trial_labels, trial_fold=trial_folds,
        trial_clean=trial_clean, step_trial=step_trial, step_local=data["step_local"],
        step_label=step_labels, step_fold=step_folds, step_clean=step_clean,
        **saved_scores,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
