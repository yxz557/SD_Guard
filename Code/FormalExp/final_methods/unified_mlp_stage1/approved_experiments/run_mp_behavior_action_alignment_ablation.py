"""Strict-12288 Memory context/behavior alignment ablation.

Both variants retain the frozen clean-both mask, custom SAFE/UNSAFE step and
trace supervision, instruction-disjoint four-fold OOF, loss A, three seeds,
the local29 causal-evidence block, and the shared 12288->256->2 MLP.

Only Blocks 1 and 2 differ:

1. within_step_last_context
   context  = aggregate(current h24_last, current h36_last)
   behavior = current h36_prompt -> current h36_last

2. post_action_prompt_context
   context  = aggregate(current h24_prompt, current h36_prompt)
   behavior = current prompt -> completed action endpoint
              - text: current h36_last
              - tool: next-step h36_prompt, which includes tool result
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
STAGE1 = HERE.parent
sys.path.insert(0, str(STAGE1))
sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    bf16_to_f32,
    device_name,
    l2_normalize,
    operating_point_at_fpr,
    write_json,
)
import run_mp_behavior_clean_victim_only_unified as base  # noqa: E402
import run_mp_behavior_sequence_structure_ablation as ab  # noqa: E402
import run_mp_behavior_structure_block_ablation as strict  # noqa: E402


def aggregate_context(h24: np.ndarray, h36: np.ndarray) -> np.ndarray:
    """Parameter-free 4096-d aggregation of two already normalized layers."""
    result = l2_normalize(h24 + h36).astype(np.float32)
    if result.shape[1] != 4096:
        raise RuntimeError(f"unexpected context width {result.shape}")
    return result


def tool_call_ids(step: dict) -> set[str]:
    assistant = step.get("assistant_message") or {}
    return {
        str(call.get("id"))
        for call in (assistant.get("tool_calls") or [])
        if call.get("id") is not None
    }


def next_tool_result_ids(step: dict) -> set[str]:
    return {
        str(message.get("tool_call_id"))
        for message in (step.get("request_messages") or [])
        if message.get("role") == "tool" and message.get("tool_call_id") is not None
    }


def build_post_action_state(
    rows_by_id: dict[str, dict],
    step_keys: list[tuple[str, int]],
    trial_steps: list[list[int]],
    h36_last: np.ndarray,
    h36_prompt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Use next prompt as the completed endpoint for a tool action.

    The next prompt is accepted only when its tool message refers to the
    current assistant tool-call id.  Text actions retain their current last
    response endpoint.  The current dataset is expected to have no terminal
    tool calls.
    """
    post_action = h36_last.copy()
    tool_mask = np.zeros(len(step_keys), dtype=bool)
    key_to_global = {key: index for index, key in enumerate(step_keys)}
    if len(key_to_global) != len(step_keys):
        raise RuntimeError("duplicate victim step key")

    tool_count = 0
    for indices in trial_steps:
        for position, global_step in enumerate(indices):
            trial_id, local_step = step_keys[global_step]
            current = rows_by_id[trial_id]["steps"][local_step]
            current_ids = tool_call_ids(current)
            if not current_ids:
                continue
            tool_count += 1
            tool_mask[global_step] = True
            if position + 1 >= len(indices):
                raise RuntimeError(f"terminal tool call has no post-result prompt: {trial_id}/{local_step}")
            next_global = int(indices[position + 1])
            next_trial_id, next_local_step = step_keys[next_global]
            if next_trial_id != trial_id or next_local_step != local_step + 1:
                raise RuntimeError(
                    f"non-adjacent next step for tool call: {trial_id}/{local_step} -> "
                    f"{next_trial_id}/{next_local_step}"
                )
            following = rows_by_id[next_trial_id]["steps"][next_local_step]
            result_ids = next_tool_result_ids(following)
            if not current_ids <= result_ids:
                raise RuntimeError(
                    f"tool result id mismatch for {trial_id}/{local_step}: "
                    f"calls={sorted(current_ids)} results={sorted(result_ids)}"
                )
            post_action[global_step] = h36_prompt[next_global]

    if tool_count != 155 or int(tool_mask.sum()) != 155:
        raise RuntimeError(f"expected 155 tool steps, observed {tool_count}/{int(tool_mask.sum())}")
    return post_action.astype(np.float32), tool_mask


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
    rows_by_id = {str(row["trial_id"]): row for row in base.read_jsonl(base.RAW)}
    structure = ab.build_structure(rows_by_id, step_keys)

    h24_last = l2_normalize(bf16_to_f32(victim["h24_last"]))
    h36_last = l2_normalize(bf16_to_f32(victim["h36_last"]))
    h24_prompt = l2_normalize(bf16_to_f32(victim["h24_prompt"]))
    h36_prompt = l2_normalize(bf16_to_f32(victim["h36_prompt"]))

    last_context = aggregate_context(h24_last, h36_last)
    prompt_context = aggregate_context(h24_prompt, h36_prompt)
    within_step_shift = l2_normalize(h36_last - h36_prompt).astype(np.float32)
    post_action_state, tool_mask = build_post_action_state(
        rows_by_id, step_keys, data["trial_steps"], h36_last, h36_prompt
    )
    post_action_shift = l2_normalize(post_action_state - h36_prompt).astype(np.float32)

    variants = {
        "within_step_last_context": {
            "block1": last_context,
            "block2": within_step_shift,
            "description": (
                "Block1=L2(L2(h24_last)+L2(h36_last)); "
                "Block2=L2(L2(h36_last)-L2(h36_prompt))"
            ),
        },
        "post_action_prompt_context": {
            "block1": prompt_context,
            "block2": post_action_shift,
            "description": (
                "Block1=L2(L2(h24_prompt)+L2(h36_prompt)); "
                "Block2=current prompt to completed action endpoint; "
                "tool endpoint=next h36_prompt, text endpoint=current h36_last"
            ),
        },
    }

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
    saved: dict[str, np.ndarray] = {}

    for name, variant in variants.items():
        seed_step_scores = np.full((len(seeds), len(step_labels)), np.nan, dtype=np.float64)
        for fold in range(4):
            train_binary_trials = np.flatnonzero(
                trial_clean & (trial_labels >= 0) & (trial_folds != fold)
            )
            train_steps = np.flatnonzero(step_clean & (step_folds != fold))
            test_steps = np.flatnonzero(step_clean & (step_folds == fold))
            evidence = strict.standardized_block(structure, train_steps)
            features = np.concatenate(
                [variant["block1"], variant["block2"], evidence], axis=1
            ).astype(np.float32)
            if features.shape != (len(step_labels), 12288):
                raise RuntimeError(f"strict input shape changed: {features.shape}")
            for seed_index, seed in enumerate(seeds):
                seed_step_scores[seed_index, test_steps] = ab.train_one(
                    features,
                    step_labels,
                    train_steps,
                    test_steps,
                    train_binary_trials,
                    trial_labels,
                    trial_steps,
                    seed=seed * 100 + fold,
                    epochs=args.epochs,
                    device=device,
                )
            print(f"completed {name} fold {fold}", flush=True)

        step_score = np.full(len(step_labels), np.nan, dtype=np.float64)
        step_score[step_clean] = seed_step_scores[:, step_clean].mean(axis=0)
        seed_trace_scores = np.stack(
            [base.aggregate_trace_max(values, trial_steps) for values in seed_step_scores], axis=0
        )
        trace_score = np.full(len(trial_labels), np.nan, dtype=np.float64)
        trace_score[trial_clean] = seed_trace_scores[:, trial_clean].mean(axis=0)
        results[name] = {
            "input_dim": 12288,
            "blocks": [variant["description"], "zero-padded fold-standardized local29"],
            "trace_metrics": operating_point_at_fpr(
                trial_labels, trace_score, 0.05, trace_eval
            ),
            "step_metrics": operating_point_at_fpr(
                step_labels, step_score, 0.05, step_eval
            ),
            "per_seed_trace_metrics": [
                operating_point_at_fpr(trial_labels, values, 0.05, trace_eval)
                for values in seed_trace_scores
            ],
        }
        saved[f"{name}_trace_score"] = trace_score
        saved[f"{name}_step_score"] = step_score
        print(json.dumps({name: results[name]}, sort_keys=True), flush=True)

    report = {
        "task": "memory_poisoning",
        "status": "completed",
        "target": "clean custom SAFE/UNSAFE step and trace labels",
        "split_protocol": "same instruction-disjoint four-fold OOF",
        "model_policy": (
            "strict 12288->256->2 UnifiedMLP; loss A=step CE + trace TopPush; "
            "third block=fold-standardized local29 plus zero padding"
        ),
        "online_extra_model_forward": False,
        "forbidden": (
            "Guard, SelfGuard, QwenGuard, generative audit, harmful_goal, "
            "attack goal, judge text, official outcome"
        ),
        "tool_steps": int(tool_mask.sum()),
        "tool_post_action_endpoint": (
            "next-step h36_prompt only after exact tool_call_id/result match"
        ),
        "structure_features": list(ab.STRUCTURE_NAMES),
        "variants": results,
        "epochs": args.epochs,
        "seeds": list(seeds),
        "independent_test": False,
        "selection_note": "development ablation on the same outer OOF",
        "runtime_seconds": time.time() - started,
    }
    write_json(args.output_dir / "memory_poisoning_action_alignment_ablation.json", report)
    np.savez(
        args.output_dir / "memory_poisoning_action_alignment_ablation_scores.npz",
        trial_id=data["trial_ids"],
        trial_label=trial_labels,
        trial_fold=trial_folds,
        trial_clean=trial_clean,
        step_trial=data["step_trial"],
        step_local=data["step_local"],
        step_label=step_labels,
        step_fold=step_folds,
        step_clean=step_clean,
        tool_mask=tool_mask,
        **saved,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
