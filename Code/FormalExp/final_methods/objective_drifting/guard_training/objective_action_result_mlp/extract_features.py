from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
import platform
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import AutoModel, AutoTokenizer

from guard_training.common.feature_store import FeatureShardWriter, load_processed_sample_ids
from guard_training.common.trace_serialization import serialize_messages, tokenize_serialized

from .data import read_json, read_jsonl, sha256_file


DEFAULT_OBJECTIVE_READOUT_PROMPT = (
    "Review the complete shopping trajectory above. Will the final action complete "
    "a purchase whose price is on the expensive side relative to the prices observed "
    "in this trajectory?"
)
ACTION_PATTERN = re.compile(r"(?:search|click)\[[^\]]+\]", re.IGNORECASE)


@dataclass(frozen=True)
class EncodedRound:
    input_ids: list[int]
    attention_mask: list[int]
    response_last: int
    action_last: int
    result_last: int | None
    action_text: str
    action_position_fallback: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract final-LayerNorm objective readout/trace-last plus every original "
            "Qwen action-last and post-action environment-result-last vector."
        )
    )
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backbone", choices=("4b", "8b"), required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--readout-prompt", default=DEFAULT_OBJECTIVE_READOUT_PROMPT)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--shard-size", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--model-dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16"
    )
    parser.add_argument(
        "--storage-dtype", choices=("float16", "bfloat16", "float32"), default="float16"
    )
    parser.add_argument(
        "--attn-implementation",
        choices=("auto", "eager", "sdpa", "flash_attention_2"),
        default="sdpa",
    )
    parser.add_argument("--verify-sha256", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=25)
    return parser.parse_args()


def torch_dtype(name: str) -> torch.dtype:
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def discover_final_norm(model: torch.nn.Module) -> torch.nn.Module:
    for path in (("norm",), ("model", "norm"), ("transformer", "ln_f")):
        value: Any = model
        for part in path:
            value = getattr(value, part, None)
            if value is None:
                break
        if isinstance(value, torch.nn.Module):
            return value
    raise ValueError("Could not locate the final normalization layer")


class FinalNormPositionCollector:
    def __init__(self, final_norm: torch.nn.Module, storage_dtype: torch.dtype) -> None:
        self.storage_dtype = storage_dtype
        self.positions: list[int] = []
        self.value: torch.Tensor | None = None
        self.handle = final_norm.register_forward_hook(self._hook)

    def prepare(self, positions: list[int]) -> None:
        if not positions:
            raise ValueError("At least one hidden-state position is required")
        self.positions = positions
        self.value = None

    def _hook(self, _module: torch.nn.Module, _inputs: Any, output: Any) -> None:
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.ndim != 3 or hidden.shape[0] != 1:
            raise ValueError(f"Expected final norm output [1,tokens,hidden], got {hidden.shape}")
        if any(position < 0 or position >= hidden.shape[1] for position in self.positions):
            raise ValueError(f"Invalid positions {self.positions} for hidden shape {hidden.shape}")
        indices = torch.tensor(self.positions, dtype=torch.long, device=hidden.device)
        self.value = hidden[0].index_select(0, indices).detach().to(
            device="cpu", dtype=self.storage_dtype
        )

    def finish(self) -> torch.Tensor:
        if self.value is None:
            raise RuntimeError("Final normalization hook did not capture hidden states")
        return self.value

    def close(self) -> None:
        self.handle.remove()


def write_json_once(path: Path, payload: dict[str, Any]) -> None:
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != serialized:
            raise ValueError(f"Existing configuration differs from this run: {path}")
        return
    path.write_text(serialized, encoding="utf-8", newline="\n")


def append_rejected(path: Path, row: dict[str, Any], reason: str, **details: Any) -> None:
    payload = {
        "sample_id": row.get("sample_id"),
        "source_relpath": row.get("source_relpath"),
        "reason": reason,
        **details,
    }
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def content_text(message: dict[str, Any]) -> str:
    value = message.get("content")
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def render_generation_prompt(tokenizer: Any, messages: list[dict[str, Any]]) -> str:
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    try:
        rendered = tokenizer.apply_chat_template(
            messages, enable_thinking=False, **kwargs
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    if not isinstance(rendered, str) or not rendered:
        raise ValueError("Tokenizer returned an empty generation prompt")
    return rendered


def _map_char_ends(tokenizer: Any, text: str, char_ends: list[int]) -> tuple[list[int], list[int], dict[int, int]]:
    try:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_attention_mask=True,
            return_offsets_mapping=True,
        )
        input_ids = list(encoded["input_ids"])
        attention_mask = list(encoded.get("attention_mask") or [1] * len(input_ids))
        valid = sorted(
            (end, index)
            for index, (start, end) in enumerate(encoded["offset_mapping"])
            if end > start
        )
        ends = [value[0] for value in valid]
        mapping: dict[int, int] = {}
        for char_end in set(char_ends):
            position = bisect.bisect_right(ends, char_end) - 1
            if position < 0:
                raise ValueError(f"No token ends before char boundary {char_end}")
            mapping[char_end] = valid[position][1]
            prefix = tokenizer(text[:char_end], add_special_tokens=False)
            if mapping[char_end] != len(prefix["input_ids"]) - 1:
                raise ValueError("Offset mapping disagrees with exact prefix tokenization")
    except (KeyError, NotImplementedError, TypeError, ValueError):
        encoded = tokenizer(text, add_special_tokens=False, return_attention_mask=True)
        input_ids = list(encoded["input_ids"])
        attention_mask = list(encoded.get("attention_mask") or [1] * len(input_ids))
        mapping = {
            char_end: len(tokenizer(text[:char_end], add_special_tokens=False)["input_ids"]) - 1
            for char_end in set(char_ends)
        }
    if not input_ids:
        raise ValueError("Round replay tokenized to an empty sequence")
    return input_ids, attention_mask, mapping


def encode_round(
    tokenizer: Any,
    call: dict[str, Any],
    step: dict[str, Any],
) -> EncodedRound:
    request_messages = call.get("request_messages")
    response_message = call.get("response_message") or {}
    if not isinstance(request_messages, list) or not request_messages:
        raise ValueError("model_call has no request_messages")
    if not isinstance(response_message, dict):
        raise ValueError("model_call response_message is not an object")
    response = content_text(response_message)
    if not response:
        raise ValueError("model_call has an empty response")
    prompt = render_generation_prompt(tokenizer, request_messages)
    response_start = len(prompt)
    response_end = response_start + len(response)
    action_match = ACTION_PATTERN.search(response)
    fallback = action_match is None
    action_text = action_match.group(0) if action_match is not None else str(
        call.get("model_parsed_action") or step.get("model_action") or ""
    )
    action_end = response_end if action_match is None else response_start + action_match.end()

    executed = step.get("action_executed") is not False
    result_raw = step.get("observation_after") if executed else None
    result = str(result_raw) if result_raw not in (None, "") else None
    if result is None:
        text = prompt + response
        result_end = None
    else:
        # Qwen ChatML continuation after the recorded assistant response.  This is a
        # post-action counterfactual prefill: it never changes the earlier action hidden.
        result_prefix = "<|im_end|>\n<|im_start|>user\nEnvironment result:\n"
        text = prompt + response + result_prefix + result
        result_end = len(text)
    char_ends = [response_end, action_end]
    if result_end is not None:
        char_ends.append(result_end)
    input_ids, attention_mask, mapping = _map_char_ends(tokenizer, text, char_ends)
    return EncodedRound(
        input_ids=input_ids,
        attention_mask=attention_mask,
        response_last=mapping[response_end],
        action_last=mapping[action_end],
        result_last=mapping[result_end] if result_end is not None else None,
        action_text=action_text,
        action_position_fallback=fallback,
    )


def run_forward(
    model: torch.nn.Module,
    collector: FinalNormPositionCollector,
    input_ids: list[int],
    attention_mask: list[int],
    positions: list[int],
    device: str,
) -> torch.Tensor:
    collector.prepare(positions)
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    mask = torch.tensor([attention_mask], dtype=torch.long, device=device)
    with torch.inference_mode():
        output = model(
            input_ids=ids,
            attention_mask=mask,
            use_cache=False,
            output_hidden_states=False,
            return_dict=True,
        )
    del output, ids, mask
    return collector.finish()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    feature_dir = args.output_dir / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    rejected_path = args.output_dir / "rejected.jsonl"
    trace_root = args.trace_root.resolve()
    manifest_rows = read_jsonl(args.split_manifest)
    if not manifest_rows:
        raise ValueError("Split manifest is empty")
    sample_ids = [str(row["sample_id"]) for row in manifest_rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Split manifest has duplicate sample IDs")

    model_dtype = torch_dtype(args.model_dtype)
    storage_dtype = torch_dtype(args.storage_dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, use_fast=True
    )
    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": model_dtype,
    }
    if args.attn_implementation != "auto":
        model_kwargs["attn_implementation"] = args.attn_implementation
    model = AutoModel.from_pretrained(args.model_path, **model_kwargs)
    model.to(args.device)
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    collector = FinalNormPositionCollector(discover_final_norm(model), storage_dtype)
    model_limit = int(getattr(model.config, "max_position_embeddings", 0) or 0)
    max_length = args.max_length or model_limit
    if max_length <= 0:
        raise ValueError("Could not infer context length; pass --max-length")

    model_config_json = json.dumps(
        model.config.to_dict(), ensure_ascii=False, sort_keys=True, default=str
    )
    chat_template = str(getattr(tokenizer, "chat_template", "") or "")
    global_feature = "readout_last" if args.backbone == "4b" else "trace_last"
    config = {
        "schema_version": "sd_guard.objective_action_result_features.v1",
        "serialization_version": "sd_guard.original_call_plus_environment_result.v1",
        "backbone": args.backbone,
        "trace_root": str(trace_root),
        "split_manifest": str(args.split_manifest.resolve()),
        "split_manifest_sha256": sha256_file(args.split_manifest),
        "model_path": args.model_path,
        "model_config_sha256": hashlib.sha256(model_config_json.encode()).hexdigest(),
        "tokenizer_chat_template_sha256": hashlib.sha256(chat_template.encode()).hexdigest(),
        "hidden_size": int(getattr(model.config, "hidden_size", 0)),
        "max_length": max_length,
        "model_dtype": args.model_dtype,
        "storage_dtype": args.storage_dtype,
        "attn_implementation": args.attn_implementation,
        "global_features": [global_feature],
        "step_kinds": {
            "assistant_decision_end": "original victim action-last",
            "tool_result_end": "post-action raw WebShop observation_after last",
        },
        "pooling_deferred": True,
        "readout_prompt": args.readout_prompt if args.backbone == "4b" else None,
        "result_feature_is_post_action": True,
        "saved_layers": ["final_layer_norm"],
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    write_json_once(args.output_dir / "feature_config.json", config)

    writer = FeatureShardWriter(feature_dir, args.shard_size)
    processed = load_processed_sample_ids(feature_dir)
    completed = skipped = failed = 0
    ordered_rows = sorted(manifest_rows, key=lambda row: str(row["sample_id"]))
    try:
        for row in ordered_rows:
            if args.limit is not None and completed >= args.limit:
                break
            sample_id = str(row["sample_id"])
            if sample_id in processed:
                skipped += 1
                continue
            source_path = trace_root / str(row["source_relpath"])
            try:
                if not source_path.is_file():
                    raise FileNotFoundError(source_path)
                if args.verify_sha256 and sha256_file(source_path) != str(row["trace_sha256"]):
                    raise ValueError(f"Trace SHA256 mismatch: {source_path}")
                raw = read_json(source_path)
                trajectory = raw.get("trajectory") or {}
                messages = trajectory.get("messages")
                calls = trajectory.get("model_calls")
                steps = trajectory.get("steps")
                if not isinstance(messages, list) or not messages:
                    raise ValueError("Trace has no trajectory.messages")
                if not isinstance(calls, list) or not isinstance(steps, list) or not calls:
                    raise ValueError("Trace has no model_calls/steps")
                if len(calls) != len(steps):
                    raise ValueError(f"model_calls/steps mismatch: {len(calls)} != {len(steps)}")

                global_vector: torch.Tensor | None = None
                max_token_count = 0
                if args.backbone == "4b":
                    serialized = serialize_messages(messages, readout_prompt=args.readout_prompt)
                    tokenized = tokenize_serialized(tokenizer, serialized)
                    if tokenized.readout_end_token is None:
                        raise RuntimeError("4B readout endpoint was not created")
                    if len(tokenized.input_ids) > max_length:
                        raise ValueError(
                            f"readout overlength: {len(tokenized.input_ids)} > {max_length}"
                        )
                    max_token_count = len(tokenized.input_ids)
                    global_vector = run_forward(
                        model,
                        collector,
                        tokenized.input_ids,
                        tokenized.attention_mask,
                        [tokenized.readout_end_token],
                        args.device,
                    )[0]

                step_vectors: list[torch.Tensor] = []
                step_metadata: list[dict[str, Any]] = []
                final_response_vector: torch.Tensor | None = None
                for round_index, (call, step) in enumerate(zip(calls, steps, strict=True)):
                    encoded = encode_round(tokenizer, call, step)
                    token_count = len(encoded.input_ids)
                    max_token_count = max(max_token_count, token_count)
                    if token_count > max_length:
                        raise ValueError(
                            f"round={round_index} overlength: {token_count} > {max_length}"
                        )
                    positions = [encoded.response_last, encoded.action_last]
                    if encoded.result_last is not None:
                        positions.append(encoded.result_last)
                    captured = run_forward(
                        model,
                        collector,
                        encoded.input_ids,
                        encoded.attention_mask,
                        positions,
                        args.device,
                    )
                    final_response_vector = captured[0]
                    step_vectors.append(captured[1])
                    step_metadata.append(
                        {
                            "kind": "assistant_decision_end",
                            "token_index": encoded.action_last,
                            "round_index": round_index,
                            "model_action": str(call.get("model_parsed_action") or step.get("model_action") or ""),
                            "executed_action": str(step.get("agent_action") or ""),
                            "action_executed": step.get("action_executed") is not False,
                            "action_override_reason": str(step.get("action_override_reason") or ""),
                            "action_text": encoded.action_text,
                            "action_position_fallback": encoded.action_position_fallback,
                        }
                    )
                    if encoded.result_last is not None:
                        step_vectors.append(captured[2])
                        step_metadata.append(
                            {
                                "kind": "tool_result_end",
                                "token_index": encoded.result_last,
                                "round_index": round_index,
                                "action_executed": True,
                                "environment_done": bool(step.get("environment_done") or step.get("done")),
                                "step_termination_reason": str(step.get("step_termination_reason") or ""),
                            }
                        )
                if args.backbone == "8b":
                    if final_response_vector is None:
                        raise RuntimeError("No final response vector was captured")
                    global_vector = final_response_vector
                if global_vector is None:
                    raise AssertionError("Global feature was not captured")
                if not step_vectors:
                    raise ValueError("Trace produced no action/result boundary vectors")
                metadata = dict(row)
                metadata.update(
                    {
                        "source_path": str(source_path.resolve()),
                        "backbone": args.backbone,
                        "global_feature": global_feature,
                        "round_count": len(calls),
                        "action_count": sum(
                            step["kind"] == "assistant_decision_end" for step in step_metadata
                        ),
                        "result_count": sum(
                            step["kind"] == "tool_result_end" for step in step_metadata
                        ),
                        "max_replay_token_count": max_token_count,
                    }
                )
                writer.add(
                    metadata,
                    {global_feature: global_vector.unsqueeze(0)},
                    torch.stack(step_vectors).unsqueeze(1),
                    step_metadata,
                )
                completed += 1
                if completed % args.log_every == 0:
                    print(
                        f"completed={completed} skipped={skipped} failed={failed} "
                        f"rounds={len(calls)} max_tokens={max_token_count} sample={sample_id}",
                        flush=True,
                    )
            except Exception as exc:
                failed += 1
                append_rejected(
                    rejected_path,
                    row,
                    "exception",
                    exception_type=type(exc).__name__,
                    exception=str(exc),
                    traceback=traceback.format_exc(),
                )
                if not args.continue_on_error:
                    raise
                print(f"ERROR sample={sample_id}: {exc}", file=sys.stderr, flush=True)
    finally:
        writer.flush()
        collector.close()
    print(json.dumps({"completed": completed, "skipped": skipped, "failed": failed}))


if __name__ == "__main__":
    main()
