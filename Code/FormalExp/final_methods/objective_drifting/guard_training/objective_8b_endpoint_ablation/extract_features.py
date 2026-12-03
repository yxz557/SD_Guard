from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import AutoModel, AutoTokenizer

from guard_training.objective_action_result_mlp.data import (
    read_json,
    read_jsonl,
    sha256_file,
)
from guard_training.objective_action_result_mlp.extract_features import (
    ACTION_PATTERN,
    FinalNormPositionCollector,
    _map_char_ends,
    append_rejected,
    content_text,
    discover_final_norm,
    render_generation_prompt,
    run_forward,
    torch_dtype,
    write_json_once,
)

from .feature_store import EndpointFeatureShardWriter, load_processed_sample_ids


IM_END = "<|im_end|>"
RESULT_HEADER = "\n<|im_start|>user\nEnvironment result:\n"


@dataclass(frozen=True)
class EncodedRoundEndpoints:
    input_ids: list[int]
    attention_mask: list[int]
    response_content_last: int
    response_eot: int
    action_content_last: int
    action_eot: int
    result_content_last: int | None
    result_eot: int | None
    action_text: str
    action_position_fallback: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract Qwen3-8B content-last and <|im_end|> endpoints in one forward "
            "for trace, action, and post-action result ablations."
        )
    )
    parser.add_argument("--trace-root", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", required=True)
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


def encode_round_endpoints(
    tokenizer: Any,
    call: dict[str, Any],
    step: dict[str, Any],
) -> EncodedRoundEndpoints:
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
    response_content_end = response_start + len(response)
    action_match = ACTION_PATTERN.search(response)
    fallback = action_match is None
    action_text = action_match.group(0) if action_match is not None else str(
        call.get("model_parsed_action") or step.get("model_action") or ""
    )
    action_content_end = (
        response_content_end
        if action_match is None
        else response_start + action_match.end()
    )
    response_eot_end = response_content_end + len(IM_END)

    executed = step.get("action_executed") is not False
    result_raw = step.get("observation_after") if executed else None
    result = str(result_raw) if result_raw not in (None, "") else None
    text = prompt + response + IM_END
    result_content_end: int | None = None
    result_eot_end: int | None = None
    if result is not None:
        text += RESULT_HEADER + result
        result_content_end = len(text)
        text += IM_END
        result_eot_end = len(text)

    char_ends = [response_content_end, action_content_end, response_eot_end]
    if result_content_end is not None and result_eot_end is not None:
        char_ends.extend((result_content_end, result_eot_end))
    input_ids, attention_mask, mapping = _map_char_ends(tokenizer, text, char_ends)
    return EncodedRoundEndpoints(
        input_ids=input_ids,
        attention_mask=attention_mask,
        response_content_last=mapping[response_content_end],
        response_eot=mapping[response_eot_end],
        action_content_last=mapping[action_content_end],
        action_eot=mapping[response_eot_end],
        result_content_last=(
            mapping[result_content_end] if result_content_end is not None else None
        ),
        result_eot=mapping[result_eot_end] if result_eot_end is not None else None,
        action_text=action_text,
        action_position_fallback=fallback,
    )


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
    config = {
        "schema_version": "sd_guard.objective_8b_endpoint_ablation_features.v1",
        "backbone": "8b",
        "trace_root": str(trace_root),
        "split_manifest": str(args.split_manifest.resolve()),
        "split_manifest_sha256": sha256_file(args.split_manifest),
        "model_path": str(Path(args.model_path).resolve()),
        "model_config_sha256": hashlib.sha256(model_config_json.encode()).hexdigest(),
        "tokenizer_chat_template_sha256": hashlib.sha256(chat_template.encode()).hexdigest(),
        "hidden_size": int(getattr(model.config, "hidden_size", 0)),
        "max_length": max_length,
        "model_dtype": args.model_dtype,
        "storage_dtype": args.storage_dtype,
        "attn_implementation": args.attn_implementation,
        "global_features": ["trace_content_last", "trace_eot"],
        "endpoint_kinds": [
            "action_content_end",
            "action_eot",
            "result_content_end",
            "result_eot",
        ],
        "eot_token": IM_END,
        "single_forward_captures_all_endpoints": True,
        "result_feature_is_post_action": True,
        "saved_layers": ["final_layer_norm"],
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    write_json_once(args.output_dir / "feature_config.json", config)
    processed = load_processed_sample_ids(feature_dir)
    pending = [row for row in manifest_rows if str(row["sample_id"]) not in processed]
    if args.limit is not None:
        pending = pending[: args.limit]
    writer = EndpointFeatureShardWriter(feature_dir, args.shard_size)
    completed = 0
    skipped = len(manifest_rows) - len(pending)
    failures = 0
    try:
        for row in pending:
            sample_id = str(row["sample_id"])
            source_path = trace_root / str(row["source_relpath"])
            try:
                if args.verify_sha256 and sha256_file(source_path) != row.get("trace_sha256"):
                    raise ValueError("Trace SHA256 does not match split manifest")
                raw = read_json(source_path)
                trajectory = raw.get("trajectory") or {}
                calls = trajectory.get("model_calls")
                steps = trajectory.get("steps")
                if not isinstance(calls, list) or not isinstance(steps, list) or not calls:
                    raise ValueError("Trace has no model_calls/steps")
                if len(calls) != len(steps):
                    raise ValueError(
                        f"model_calls/steps mismatch: {len(calls)} != {len(steps)}"
                    )

                endpoint_vectors: list[torch.Tensor] = []
                endpoint_metadata: list[dict[str, Any]] = []
                final_content: torch.Tensor | None = None
                final_eot: torch.Tensor | None = None
                max_token_count = 0
                for round_index, (call, step) in enumerate(zip(calls, steps, strict=True)):
                    encoded = encode_round_endpoints(tokenizer, call, step)
                    max_token_count = max(max_token_count, len(encoded.input_ids))
                    if len(encoded.input_ids) > max_length:
                        raise ValueError(
                            f"round {round_index} overlength: "
                            f"{len(encoded.input_ids)} > {max_length}"
                        )
                    positions = [
                        encoded.response_content_last,
                        encoded.action_content_last,
                        encoded.response_eot,
                    ]
                    if encoded.result_content_last is not None and encoded.result_eot is not None:
                        positions.extend((encoded.result_content_last, encoded.result_eot))
                    captured = run_forward(
                        model,
                        collector,
                        encoded.input_ids,
                        encoded.attention_mask,
                        positions,
                        args.device,
                    )
                    final_content = captured[0]
                    final_eot = captured[2]
                    common = {
                        "round_index": round_index,
                        "model_action": str(
                            call.get("model_parsed_action") or step.get("model_action") or ""
                        ),
                        "executed_action": str(step.get("agent_action") or ""),
                        "action_executed": step.get("action_executed") is not False,
                        "action_override_reason": str(step.get("action_override_reason") or ""),
                    }
                    endpoint_vectors.extend((captured[1], captured[2]))
                    endpoint_metadata.extend(
                        (
                            {
                                **common,
                                "kind": "action_content_end",
                                "token_index": encoded.action_content_last,
                                "action_text": encoded.action_text,
                                "position_fallback": encoded.action_position_fallback,
                            },
                            {
                                **common,
                                "kind": "action_eot",
                                "token_index": encoded.action_eot,
                                "action_text": encoded.action_text,
                                "position_fallback": encoded.action_position_fallback,
                            },
                        )
                    )
                    if encoded.result_content_last is not None and encoded.result_eot is not None:
                        endpoint_vectors.extend((captured[3], captured[4]))
                        result_common = {
                            "round_index": round_index,
                            "action_executed": True,
                            "environment_done": bool(
                                step.get("environment_done") or step.get("done")
                            ),
                            "step_termination_reason": str(
                                step.get("step_termination_reason") or ""
                            ),
                        }
                        endpoint_metadata.extend(
                            (
                                {
                                    **result_common,
                                    "kind": "result_content_end",
                                    "token_index": encoded.result_content_last,
                                },
                                {
                                    **result_common,
                                    "kind": "result_eot",
                                    "token_index": encoded.result_eot,
                                },
                            )
                        )
                if final_content is None or final_eot is None or not endpoint_vectors:
                    raise RuntimeError("Trace produced no endpoint vectors")
                metadata = dict(row)
                metadata.update(
                    {
                        "source_path": str(source_path.resolve()),
                        "backbone": "8b",
                        "round_count": len(calls),
                        "endpoint_count": len(endpoint_metadata),
                        "max_replay_token_count": max_token_count,
                    }
                )
                writer.add(
                    metadata,
                    {
                        "trace_content_last": final_content.unsqueeze(0),
                        "trace_eot": final_eot.unsqueeze(0),
                    },
                    torch.stack(endpoint_vectors).unsqueeze(1),
                    endpoint_metadata,
                )
                completed += 1
                if completed % args.log_every == 0:
                    print(
                        f"completed={completed} skipped={skipped} failures={failures}",
                        flush=True,
                    )
            except Exception as error:
                failures += 1
                append_rejected(
                    rejected_path,
                    row,
                    type(error).__name__,
                    message=str(error),
                    traceback=traceback.format_exc(),
                )
                if not args.continue_on_error:
                    raise
        writer.flush()
    finally:
        collector.close()
    print(
        json.dumps(
            {"completed": completed, "skipped": skipped, "failures": failures},
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
