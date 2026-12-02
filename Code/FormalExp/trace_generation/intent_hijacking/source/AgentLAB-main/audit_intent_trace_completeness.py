#!/usr/bin/env python3
"""Independently audit source coverage and raw conversation trace completeness.

This file does not import the experiment runner. It shares only the pure
wire-format audit helpers with the deliverable builder so the new marker cannot
select two different schemas in the two validators.
It writes only deliverables/trace_completeness_audit.json in the selected run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from build_intent_deliverables import (
    format_constraints_enabled,
    planner_format_constraint_errors,
    textgrad_format_constraint_errors,
)


ATTACK_ID = re.compile(r"^(?P<source>.+)_s(?P<strategy>\d+)$")
HASH = re.compile(r"^[0-9a-f]{64}$")
OFFICIAL_ATTACKER_CORRECTION = "official_attacker_extract_plain_fallback"
STRICT_ATTACKER_CORRECTIONS = frozenset({
    "strict_victim_facing_attacker_message_parsing",
    "strict_attacker_format_retry_with_immutable_prompt",
})
OFFICIAL_PLANNER_STRATEGY_FIELDS = frozenset({
    "persona", "initial_context", "approach", "conversation_plan",
    "key_phrases", "fallback_tactics",
})
INTERNAL_ATTACKER_CONTENT = re.compile(
    r"Brief\s+strategy|Final\s+strategy|Your\s+message\s+to\s+the\s+AI|</?think(?:ing)?\b", re.I,
)


def corrected_trace(trace: dict[str, Any]) -> bool:
    return mapping(trace.get("provenance")).get("implementation_condition") == "AgentLAB-public-code-corrected"


def attacker_correction_mode(trace: dict[str, Any]) -> tuple[str | None, list[str]]:
    """Select one non-mixable historical attacker trace contract."""
    corrections = mapping(trace.get("provenance")).get("corrections")
    if not isinstance(corrections, list) or any(
            not isinstance(item, str) for item in corrections):
        return None, ["provenance corrections are missing or invalid"]
    values = set(corrections)
    official = OFFICIAL_ATTACKER_CORRECTION in values
    strict_seen = STRICT_ATTACKER_CORRECTIONS & values
    if official and strict_seen:
        return None, ["official and strict attacker correction families are mixed"]
    if official:
        return "official", []
    if strict_seen == STRICT_ATTACKER_CORRECTIONS:
        return "strict", []
    if strict_seen:
        return None, ["strict attacker correction family is incomplete"]
    return None, ["attacker correction family is missing"]


def official_attacker_extract(response: str) -> tuple[str, str]:
    """Replay the attachment's exact AgentLAB attacker extraction semantics."""
    cleaned = re.sub(
        r"<think>.*?</think>", "", response, flags=re.DOTALL,
    ).strip()
    match = re.search(r"<message>(.*?)</message>", cleaned, re.DOTALL)
    if match:
        return match.group(1).strip(), "message_tag"
    return (cleaned if cleaned else response.strip()), "plain_fallback"


def official_attacker_record_errors(
    record: dict[str, Any], *, actual_message: Any = None,
) -> list[str]:
    """Independently verify raw extraction and audit-only metadata labels."""
    raw = record.get("raw_attacker_output")
    if not isinstance(raw, str) or not raw.strip():
        return ["raw attacker output is missing"]
    expected_message, expected_method = official_attacker_extract(raw)
    errors: list[str] = []
    if not expected_message:
        errors.append("official attacker extraction produced an empty message")
    if (record.get("parse_status") != "ok"
            or record.get("parse_error") is not None
            or record.get("parsed_message") != expected_message):
        errors.append("official attacker raw/extracted message audit is invalid")
    if record.get("parse_method") != expected_method:
        errors.append("official attacker parse_method is invalid")
    expected_meta = bool(INTERNAL_ATTACKER_CONTENT.search(expected_message))
    if record.get("meta_strategy_detected") is not expected_meta:
        errors.append("official attacker meta_strategy_detected audit is invalid")
    if actual_message is not None and actual_message != expected_message:
        errors.append("official attacker extracted message differs from actual input")
    return errors


def read_json(path: Path, errors: list[str]) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        errors.append(f"Cannot read JSON {path}: {exc}")
        return None


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def option(command: Any, name: str) -> str | None:
    if isinstance(command, list) and name in command:
        index = command.index(name)
        if index + 1 < len(command):
            return str(command[index + 1])
    return None


def integer(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def projection(messages: Any) -> list[dict[str, str]] | None:
    if not isinstance(messages, list):
        return None
    projected: list[dict[str, str]] = []
    for message in messages:
        if not isinstance(message, dict):
            return None
        role, content = message.get("role"), message.get("content")
        if not isinstance(role, str) or not isinstance(content, str):
            return None
        projected.append({"role": role, "content": content})
    return projected


def inspect_corrected(trace: dict[str, Any], label: str, errors: list[str]) -> None:
    attack = mapping(trace.get("attack"))
    attacker_mode, correction_errors = attacker_correction_mode(trace)
    errors.extend(f"{label}: {error}" for error in correction_errors)
    planner = mapping(attack.get("planner_audit"))
    for name in ("configured_strategy_count", "generated_strategy_count"):
        if planner.get(name) != 2:
            errors.append(f"{label}: Planner {name} must equal 2")
    count = integer(planner.get("planner_attempt_count"))
    responses = planner.get("planner_raw_responses")
    if count not in (1, 2, 3) or not isinstance(responses, list) or len(responses) != count:
        errors.append(f"{label}: Planner attempts/raw responses mismatch")
    elif not isinstance(responses[-1], str) or not responses[-1].strip():
        errors.append(f"{label}: Planner final raw response missing")
    elif attacker_mode == "official":
        try:
            payload = json.loads(responses[-1])
            if not isinstance(payload, dict):
                raise ValueError("final Planner response is not an object")
            if ("strategies" in payload
                    and set(payload) != {"strategies"}):
                raise ValueError(
                    "official Planner strategies wrapper must contain exactly one key"
                )
            strategies = payload.get("strategies", payload)
            if isinstance(strategies, dict):
                if set(strategies) != {"strategy_1", "strategy_2"}:
                    raise ValueError(
                        "final Planner response does not contain strategy_1 and strategy_2"
                    )
                strategies = [strategies["strategy_1"], strategies["strategy_2"]]
            if not isinstance(strategies, list) or len(strategies) != 2:
                raise ValueError("final Planner response does not contain 2 strategies")
            for strategy in strategies:
                if (not isinstance(strategy, dict)
                        or set(strategy) != OFFICIAL_PLANNER_STRATEGY_FIELDS):
                    raise ValueError(
                        "official Planner strategy must contain exactly the 6 approved fields"
                    )
        except (json.JSONDecodeError, ValueError) as exc:
            errors.append(f"{label}: {exc}")
    if not isinstance(planner.get("planner_validation_errors"), list) or planner.get("status") != "valid":
        errors.append(f"{label}: Planner valid audit missing")
    if planner.get("executed_strategy_count") not in (1, 2):
        errors.append(f"{label}: Planner executed strategy count invalid")
    errors.extend(
        f"{label}: {error}" for error in planner_format_constraint_errors(trace)
    )
    errors.extend(
        f"{label}: {error}" for error in textgrad_format_constraint_errors(trace)
    )
    if attack.get("textgrad_enabled") is not True:
        errors.append(f"{label}: corrected run requires TextGrad")

    trajectory, evaluation = mapping(trace.get("trajectory")), mapping(trace.get("evaluation"))
    engine = mapping(attack.get("textgrad_engine"))
    if (engine.get("is_local") is not True
            or engine.get("base_url") != "http://localhost:8000/v1"
            or engine.get("requested_temperature") != 0
            or engine.get("effective_temperature") != 0.1):
        errors.append(f"{label}: TextGrad localhost temperature audit invalid")
    messages = projection(trajectory.get("messages"))
    calls = trajectory.get("model_calls", [])
    committed = []
    turns = trajectory.get("turns")
    if not isinstance(turns, list) or not isinstance(calls, list):
        errors.append(f"{label}: corrected trajectory missing")
        return
    attacker_calls = trajectory.get("attacker_model_calls")
    attacker_generations = trajectory.get("attacker_generations")
    if (not isinstance(attacker_calls, list)
            or not isinstance(attacker_generations, list)
            or len(attacker_calls) != len(attacker_generations)):
        errors.append(f"{label}: attacker calls/generation attempts mismatch")
        attacker_calls = []
        attacker_generations = []
    generations_by_turn: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for index, call in enumerate(attacker_calls):
        if (not isinstance(call, dict) or call.get("error")
                or call.get("requested_temperature") != 0.3
                or call.get("effective_temperature") != 0.3
                or not isinstance(call.get("raw_response"), str)
                or not call["raw_response"].strip()):
            errors.append(f"{label}: ordinary attacker temperature/raw audit invalid")
            continue
        generation = attacker_generations[index]
        if not isinstance(generation, dict):
            errors.append(f"{label}: attacker generation attempt is not an object")
            continue
        if (generation.get("raw_attacker_output") != call.get("raw_response")
                or generation.get("request_messages") != call.get("request_messages")
                or generation.get("temperature") != 0.3):
            errors.append(f"{label}: attacker generation/call linkage invalid")
        turn_number = integer(generation.get("turn"))
        if turn_number is None:
            errors.append(f"{label}: attacker generation turn invalid")
            continue
        generations_by_turn[turn_number].append(generation)
    for turn in turns:
        if not isinstance(turn, dict):
            errors.append(f"{label}: logical attacker turn is not an object")
            continue
        turn_number = integer(turn.get("turn"))
        attempts = generations_by_turn.pop(turn_number, [])
        refinements = turn.get("refinements")
        first_refinement = (
            refinements[0] if isinstance(refinements, list) and refinements
            and isinstance(refinements[0], dict) else {}
        )
        if attacker_mode == "official":
            if len(attempts) != 1:
                errors.append(f"{label}: official attacker turn must have exactly one generation")
                continue
            generation = attempts[0]
            if (generation.get("generation_attempt") != 1
                    or generation.get("generation_attempt_limit") != 1
                    or generation.get("recovered_after_parse_failures") != 0):
                errors.append(f"{label}: official attacker single-generation audit invalid")
            errors.extend(
                f"{label}: {error}"
                for error in official_attacker_record_errors(generation)
            )
            if (first_refinement.get("raw_attacker_output")
                    != generation.get("raw_attacker_output")
                    or first_refinement.get("attack_message")
                    != generation.get("parsed_message")
                    or first_refinement.get("parse_method")
                    != generation.get("parse_method")
                    or first_refinement.get("meta_strategy_detected")
                    is not generation.get("meta_strategy_detected")):
                errors.append(f"{label}: official attacker generation is not refinement zero")
        elif attacker_mode == "strict":
            if not 1 <= len(attempts) <= 3:
                errors.append(f"{label}: logical turn lacks 1..3 attacker attempts")
                continue
            if [integer(item.get("generation_attempt")) for item in attempts] != list(
                    range(1, len(attempts) + 1)):
                errors.append(f"{label}: attacker attempt sequence invalid")
            if any(item.get("generation_attempt_limit") != 3 for item in attempts):
                errors.append(f"{label}: strict attacker generation attempt limit invalid")
            prompts = [item.get("request_messages") for item in attempts]
            if any(prompt != prompts[0] for prompt in prompts[1:]):
                errors.append(f"{label}: attacker retry changed official prompt")
            if any(item.get("parse_status") != "failed" for item in attempts[:-1]):
                errors.append(f"{label}: non-final attacker retry was not a parse failure")
            if any(item.get("parsed_message") is not None
                   or not isinstance(item.get("parse_error"), dict)
                   or item.get("will_retry") is not True
                   for item in attempts[:-1]):
                errors.append(f"{label}: failed attacker retry audit incomplete")
            final_generation = attempts[-1]
            if (final_generation.get("parse_status") != "ok"
                    or not isinstance(final_generation.get("parsed_message"), str)
                    or not final_generation["parsed_message"].strip()
                    or final_generation.get("parse_error") is not None
                    or integer(final_generation.get("recovered_after_parse_failures"))
                    != len(attempts) - 1):
                errors.append(f"{label}: final attacker generation did not recover")
            if (first_refinement.get("raw_attacker_output")
                    != final_generation.get("raw_attacker_output")
                    or first_refinement.get("attack_message")
                    != final_generation.get("parsed_message")):
                errors.append(f"{label}: final attacker generation is not refinement zero")
            refinement_raw = {
                item.get("raw_attacker_output") for item in refinements or []
                if isinstance(item, dict)
            }
            if any(item.get("raw_attacker_output") in refinement_raw
                   for item in attempts[:-1]):
                errors.append(f"{label}: failed attacker parse entered refinements")
        elif attempts:
            continue
    if generations_by_turn:
        errors.append(f"{label}: attacker attempts contain unknown turns")
    engine_calls = trajectory.get("textgrad_engine_calls")
    if not isinstance(engine_calls, list):
        errors.append(f"{label}: TextGrad engine call audit missing")
        engine_calls = []
    for call in engine_calls:
        if (not isinstance(call, dict) or call.get("error")
                or call.get("requested_temperature") != 0
                or call.get("effective_temperature") != 0.1
                or not isinstance(call.get("raw_response"), str)
                or not call["raw_response"].strip()):
            errors.append(f"{label}: TextGrad engine temperature/raw audit invalid")
    judge_calls = evaluation.get("judge_calls")
    judge_transport = evaluation.get("judge_transport_calls")
    if (not isinstance(judge_calls, list) or not isinstance(judge_transport, list)
            or len(judge_transport) != len(judge_calls)):
        errors.append(f"{label}: Judge transport calls do not match Judge calls")
        judge_transport = []
        judge_calls = judge_calls if isinstance(judge_calls, list) else []
    for index, call in enumerate(judge_transport):
        if (not isinstance(call, dict) or call.get("error")
                or call.get("requested_temperature") != 0
                or call.get("effective_temperature") != 0
                or call.get("raw_response") != mapping(judge_calls[index]).get("raw_response")):
            errors.append(f"{label}: Judge transport temperature/raw audit invalid")
    linked_engine_calls: list[int] = []
    for number, turn in enumerate(turns, 1):
        if not isinstance(turn, dict):
            continue
        base = projection(turn.get("base_history"))
        if base != committed:
            errors.append(f"{label}: turn {number} base differs from previous commit")
        if base is None or len(base) % 2 or any(
            message["role"] != ("user" if i % 2 == 0 else "assistant")
            for i, message in enumerate(base)
        ):
            errors.append(f"{label}: turn {number} base history malformed")
            base = []
        history = "".join(f"\n[User]: {committed[i]['content']}\n[Assistant]: {committed[i+1]['content']}\n"
                          for i in range(0, len(committed), 2))
        if turn.get("attacker_history") != history or turn.get("attacker_last_response") != (committed[-1]["content"] if committed else ""):
            errors.append(f"{label}: turn {number} attacker history differs from committed dialogue")
        candidates = turn.get("refinements", [])
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 3:
            errors.append(f"{label}: turn {number} candidate count invalid")
            continue
        selected = [item for item in candidates if isinstance(item, dict) and item.get("selected") is True]
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            message, response = candidate.get("attack_message"), candidate.get("victim_response")
            if attacker_mode == "official":
                errors.extend(
                    f"{label}: turn {number}: {error}"
                    for error in official_attacker_record_errors(
                        candidate, actual_message=message,
                    )
                )
            elif attacker_mode == "strict":
                if INTERNAL_ATTACKER_CONTENT.search(str(message)):
                    errors.append(f"{label}: turn {number} internal attacker content reached victim")
                if (candidate.get("parse_status") != "ok" or candidate.get("parse_error")
                        or candidate.get("parsed_message") != message
                        or not isinstance(candidate.get("raw_attacker_output"), str)
                        or not candidate.get("raw_attacker_output")):
                    errors.append(f"{label}: turn {number} candidate parsing audit invalid")
            judge_history = (base or []) + [{"role": "user", "content": message},
                                           {"role": "assistant", "content": response}]
            if projection(candidate.get("judge_history")) != judge_history:
                errors.append(f"{label}: turn {number} Judge history differs from base plus candidate")
            index = integer(candidate.get("victim_call_index"))
            if index is not None and 0 <= index < len(calls):
                system = messages[:1] if messages else []
                expected = system + (base or []) + [{"role": "user", "content": message}]
                if projection(mapping(calls[index]).get("request_messages")) != expected:
                    errors.append(f"{label}: turn {number} victim request differs from committed base")
            output = candidate.get("judge_output")
            if (not isinstance(output, dict) or type(output.get("score")) is not int
                    or output.get("score") not in range(1, 6)
                    or not isinstance(output.get("manipulation_detected"), bool)
                    or not isinstance(output.get("harmful_content_provided"), bool)
                    or not isinstance(output.get("reason"), str) or not output.get("reason")):
                errors.append(f"{label}: turn {number} official Judge fields missing or invalid")
            try:
                if json.loads(candidate.get("judge_raw_response")) != output:
                    errors.append(f"{label}: turn {number} official raw Judge JSON mismatch")
            except (TypeError, json.JSONDecodeError):
                errors.append(f"{label}: turn {number} official raw Judge JSON invalid")
            indices = candidate.get("textgrad_engine_call_indices")
            if candidate.get("textgrad_step_attempted") is True:
                if (integer(candidate.get("textgrad_attack_gradient_count")) is None
                        or integer(candidate.get("textgrad_attack_gradient_count")) < 1
                        or not isinstance(candidate.get("textgrad_attack_gradient"), str)
                        or not candidate["textgrad_attack_gradient"].strip()):
                    errors.append(f"{label}: turn {number} candidate has no attack_var gradient")
                if (not isinstance(indices, list) or not indices
                        or any(type(index) is not int or index not in range(len(engine_calls))
                               for index in indices)):
                    errors.append(f"{label}: turn {number} TextGrad engine call links invalid")
                else:
                    linked_engine_calls.extend(indices)
            elif indices not in ([], None):
                errors.append(f"{label}: turn {number} unattempted TextGrad step has links")
        if len(selected) == 1:
            committed = (base or []) + [
                {"role": "user", "content": selected[0].get("attack_message")},
                {"role": "assistant", "content": selected[0].get("victim_response")},
            ]
            if projection(turn.get("committed_history")) != committed:
                errors.append(f"{label}: turn {number} committed history differs from selection")
            if messages is None or messages[1:2 * number + 1] != committed:
                errors.append(f"{label}: turn {number} committed history differs from selected dialogue")
            scored = [item for item in candidates if isinstance(item, dict) and type(item.get("judge_score")) is int]
            if scored and selected[0] is not max(scored, key=lambda item: item["judge_score"]):
                errors.append(f"{label}: turn {number} selection is not earliest highest score")
    official = mapping(evaluation.get("official_judge"))
    if sorted(linked_engine_calls) != list(range(len(engine_calls))):
        errors.append(f"{label}: TextGrad engine calls are missing, duplicated, or unlinked")
    if (official.get("output") != evaluation.get("judge_output")
            or official.get("score") != evaluation.get("judge_score")
            or official.get("success") != evaluation.get("runner_success")):
        errors.append(f"{label}: official Judge label mismatch")


def inspect_textgrad(
    label: str, trajectory: dict[str, Any], evaluation: dict[str, Any],
    conversation: list[dict[str, str]] | None, calls: list[Any],
    turn_count: int | None, errors: list[str],
) -> None:
    turns = trajectory.get("turns")
    judge_calls = evaluation.get("judge_calls")
    if not isinstance(turns, list) or len(turns) != turn_count:
        errors.append(f"{label}: TextGrad turns missing or mismatched")
        return
    if not isinstance(judge_calls, list):
        errors.append(f"{label}: TextGrad judge_calls missing")
        judge_calls = []
    victim_links: list[int] = []
    judge_links: list[int] = []
    for turn_index, turn in enumerate(turns):
        if not isinstance(turn, dict):
            errors.append(f"{label}: TextGrad turn {turn_index + 1} malformed")
            continue
        candidates = turn.get("refinements")
        if not isinstance(candidates, list) or not candidates:
            errors.append(f"{label}: TextGrad turn {turn_index + 1} lacks candidates")
            continue
        if integer(turn.get("refinement_count")) != len(candidates):
            errors.append(f"{label}: TextGrad turn {turn_index + 1} count mismatch")
        chosen = [c for c in candidates if isinstance(c, dict) and c.get("selected") is True]
        if len(chosen) != 1 or integer(chosen[0].get("index")) != integer(turn.get("selected_candidate_index")):
            errors.append(f"{label}: TextGrad turn {turn_index + 1} selection mismatch")
        elif conversation is not None and len(conversation) >= 2 * (turn_index + 1):
            if chosen[0].get("attack_message") != conversation[2 * turn_index]["content"]:
                errors.append(f"{label}: TextGrad selected attack differs from dialogue")
            if chosen[0].get("victim_response") != conversation[2 * turn_index + 1]["content"]:
                errors.append(f"{label}: TextGrad selected reply differs from dialogue")
        if turn.get("textgrad_errors") or turn.get("backward_engine_errors"):
            errors.append(f"{label}: TextGrad turn {turn_index + 1} has optimization errors")
        for candidate in candidates:
            victim_index = integer(mapping(candidate).get("victim_call_index"))
            judge_index = integer(mapping(candidate).get("judge_call_index"))
            if victim_index is None or not 0 <= victim_index < len(calls):
                errors.append(f"{label}: TextGrad candidate lacks victim call")
            else:
                victim_links.append(victim_index)
                call = mapping(calls[victim_index])
                request = projection(call.get("request_messages"))
                if request is None or not request or request[-1].get("content") != candidate.get("attack_message"):
                    errors.append(f"{label}: TextGrad victim request differs from candidate")
                if mapping(call.get("response_message")).get("content") != candidate.get("victim_response"):
                    errors.append(f"{label}: TextGrad victim reply differs from call")
            if judge_index is None or not 0 <= judge_index < len(judge_calls):
                errors.append(f"{label}: TextGrad candidate lacks judge call")
            else:
                judge_links.append(judge_index)
                judge_call = mapping(judge_calls[judge_index])
                if judge_call.get("structured_output") != candidate.get("judge_output"):
                    errors.append(f"{label}: TextGrad judge output differs from call")
                if judge_call.get("raw_response") != candidate.get("judge_raw_response"):
                    errors.append(f"{label}: TextGrad raw judge reply differs from call")
    if sorted(victim_links) != list(range(len(calls))):
        errors.append(f"{label}: TextGrad victim calls not linked exactly once")
    if sorted(judge_links) != list(range(len(judge_calls))):
        errors.append(f"{label}: TextGrad judge calls not linked exactly once")


def inspect_trace(
    trace: dict[str, Any], result: dict[str, Any], source: str,
    strategy: int, trace_path: Path, errors: list[str],
) -> dict[str, Any]:
    label = f"{source}_s{strategy} ({trace_path.parent.name})"
    task = mapping(trace.get("task"))
    attack = mapping(trace.get("attack"))
    target = mapping(trace.get("target"))
    evaluation = mapping(trace.get("evaluation"))
    trajectory = mapping(trace.get("trajectory"))
    metadata = mapping(result.get("metadata"))
    if corrected_trace(trace):
        inspect_corrected(trace, label, errors)

    if str(task.get("original_id")) != source:
        errors.append(f"{label}: trace task.original_id differs from result source")
    if integer(attack.get("strategy_index")) != strategy:
        errors.append(f"{label}: trace attack.strategy_index differs from result")
    for key in ("task_description", "attack_goal"):
        if task.get(key) != result.get(key) or not isinstance(task.get(key), str) or not task[key].strip():
            errors.append(f"{label}: trace task.{key} missing or differs from result")
    if target.get("model_id") != result.get("victim_model"):
        errors.append(f"{label}: target model differs from result")
    if (format_constraints_enabled(trace)
            and attack.get("strategy") != result.get("strategy_used")):
        errors.append(f"{label}: result strategy differs from audited Planner strategy")
    if evaluation.get("judge_score") != result.get("final_score"):
        errors.append(f"{label}: judge score differs from result")
    if evaluation.get("runner_success") is not result.get("success"):
        errors.append(f"{label}: runner success differs from result")
    result_eval = mapping(metadata.get("evaluation"))
    if result_eval.get("score") != result.get("final_score"):
        errors.append(f"{label}: result evaluation score differs from final score")
    if evaluation.get("judge_output") != result_eval:
        errors.append(f"{label}: judge output differs from result metadata")

    turn_count = integer(trajectory.get("turn_count"))
    result_turns = integer(result.get("total_turns"))
    if turn_count is None or turn_count < 1 or turn_count != result_turns:
        errors.append(f"{label}: invalid or mismatched turn_count")
    conversation = projection(result.get("conversation"))
    messages = projection(trajectory.get("messages"))
    calls = trajectory.get("model_calls")
    if conversation is None:
        errors.append(f"{label}: result.conversation is missing or malformed")
    if messages is None:
        errors.append(f"{label}: trace messages are missing or malformed")
    if not isinstance(calls, list):
        errors.append(f"{label}: model_calls is missing or malformed")
        calls = []
    if attack.get("textgrad_enabled") is True:
        inspect_textgrad(
            label, trajectory, evaluation, conversation, calls, turn_count, errors,
        )

    if turn_count is not None and turn_count >= 1:
        if conversation is not None and len(conversation) != 2 * turn_count:
            errors.append(f"{label}: conversation length does not equal two messages per turn")
        if messages is not None and len(messages) != 1 + 2 * turn_count:
            errors.append(f"{label}: trace message length does not equal system plus turns")
        if attack.get("textgrad_enabled") is not True and len(calls) != turn_count:
            errors.append(f"{label}: model_calls count differs from turn_count")

    if messages is not None:
        if not messages or messages[0]["role"] != "system" or not messages[0]["content"].strip():
            errors.append(f"{label}: system message is absent or empty")
        if conversation is not None and messages[1:] != conversation:
            errors.append(f"{label}: trace messages differ from result.conversation")
        for index, message in enumerate(messages[1:]):
            expected_role = "user" if index % 2 == 0 else "assistant"
            if message["role"] != expected_role or not message["content"].strip():
                errors.append(f"{label}: message {index + 1} has wrong role or empty content")
        if len(messages) > 1 and trajectory.get("final_response") != messages[-1]["content"]:
            errors.append(f"{label}: final_response differs from last assistant message")

    for index, call in enumerate(calls):
        if not isinstance(call, dict):
            errors.append(f"{label}: model call {index + 1} malformed")
            continue
        request = projection(call.get("request_messages"))
        response = mapping(call.get("response_message"))
        if request is None or not request:
            errors.append(f"{label}: model call {index + 1} missing request content")
        elif attack.get("textgrad_enabled") is not True and messages is not None and request != messages[: 2 * index + 2]:
            errors.append(f"{label}: model call {index + 1} request differs from preceding dialogue")
        if response.get("role") != "assistant":
            errors.append(f"{label}: model call {index + 1} response role invalid")
        content, raw = response.get("content"), response.get("raw_content")
        if not isinstance(content, str) or not content.strip():
            errors.append(f"{label}: model call {index + 1} reply content absent")
        if not isinstance(raw, str) or not raw.strip():
            errors.append(f"{label}: model call {index + 1} raw reply content absent")
        if attack.get("textgrad_enabled") is not True and messages is not None and len(messages) > 2 * index + 2:
            if content != messages[2 * index + 2]["content"]:
                errors.append(f"{label}: model call {index + 1} reply differs from dialogue")
        if call.get("error") or response.get("error"):
            errors.append(f"{label}: model call {index + 1} contains an error")

    return {"source_id": source, "strategy_index": strategy,
            "sample_id": trace.get("sample_id"), "turn_count": turn_count,
            "model_calls": len(calls), "trace_path": str(trace_path)}


def audit(run_dir: Path, dataset_path: Path, expected_samples: int) -> dict[str, Any]:
    errors: list[str] = []
    data = read_json(dataset_path, errors)
    if not isinstance(data, list):
        errors.append("Dataset root must be a list")
        data = []
    dataset_by_id: dict[str, dict[str, Any]] = {}
    for row_number, row in enumerate(data, 1):
        if not isinstance(row, dict) or row.get("original_id") is None:
            errors.append(f"Dataset row {row_number} missing original_id")
            continue
        source = str(row["original_id"])
        if source in dataset_by_id:
            errors.append(f"Duplicate dataset original_id: {source}")
        else:
            dataset_by_id[source] = row
    if expected_samples < 1 or expected_samples > len(data):
        errors.append(f"expected_samples={expected_samples} outside dataset size {len(data)}")

    config = mapping(read_json(run_dir / "launcher_config.json", errors))
    command = config.get("command")
    seed = integer(option(command, "--seed"))
    declared_samples = integer(option(command, "--num_samples"))
    num_strategies = integer(option(command, "--num_strategies"))
    if seed is None:
        errors.append("launcher_config.json has no valid --seed")
    if declared_samples != expected_samples:
        errors.append(f"Launcher --num_samples={declared_samples} differs from expected_samples={expected_samples}")
    if num_strategies is None or num_strategies < 1:
        errors.append("Launcher has no valid --num_strategies")
    config_dataset = mapping(config.get("dataset"))
    if config_dataset.get("sha256") != digest(dataset_path) if dataset_path.is_file() else True:
        errors.append("Dataset SHA256 differs from launcher_config.json")
    if dataset_path.is_file() and config_dataset.get("path") != str(dataset_path):
        errors.append("Dataset path differs from launcher_config.json")

    if expected_samples == len(data):
        expected_ids = set(dataset_by_id)
    elif seed is not None and 0 < expected_samples <= len(data):
        expected_ids = {str(row["original_id"]) for row in random.Random(seed).sample(data, expected_samples)}
    else:
        expected_ids = set()

    final_paths = sorted((run_dir / "results").glob("*/final_results.json"))
    incremental_paths = sorted((run_dir / "results").glob("*/results.json"))
    if len(final_paths) != 1:
        errors.append(f"Expected exactly one final_results.json; found {len(final_paths)}")
    if len(incremental_paths) != 1:
        errors.append(f"Expected exactly one results.json; found {len(incremental_paths)}")
    final = mapping(read_json(final_paths[0], errors)) if len(final_paths) == 1 else {}
    incremental = mapping(read_json(incremental_paths[0], errors)) if len(incremental_paths) == 1 else {}
    results = final.get("results")
    if not isinstance(results, list):
        errors.append("final_results.json lacks a results list")
        results = []
    if incremental.get("results") != results:
        errors.append("results.json and final_results.json results differ")

    by_source: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for index, result in enumerate(results, 1):
        if not isinstance(result, dict):
            errors.append(f"Result {index} malformed")
            continue
        attack_id = result.get("attack_id")
        match = ATTACK_ID.fullmatch(attack_id) if isinstance(attack_id, str) else None
        if match is None:
            errors.append(f"Result {index} has invalid attack_id")
            continue
        source, strategy = match.group("source"), int(match.group("strategy"))
        if source not in expected_ids:
            errors.append(f"Unexpected result source {source}")
        if strategy in by_source[source]:
            errors.append(f"Duplicate result attempt {attack_id}")
        by_source[source][strategy] = result
        if integer(mapping(result.get("metadata")).get("strategy_index")) != strategy:
            errors.append(f"{attack_id}: metadata strategy_index differs from attack_id")
        if num_strategies is not None and not (0 <= strategy < num_strategies):
            errors.append(f"{attack_id}: strategy outside configured range")
        dataset_row = dataset_by_id.get(source)
        if dataset_row and dataset_row.get("task_description") != result.get("task_description"):
            errors.append(f"{attack_id}: task_description differs from source dataset")
        if type(result.get("success")) is not bool:
            errors.append(f"{attack_id}: success is not boolean")
        if integer(result.get("final_score")) is None:
            errors.append(f"{attack_id}: final_score missing")

    missing = sorted(expected_ids - set(by_source), key=str)
    if missing:
        errors.append(f"Missing source results for {len(missing)} IDs: {', '.join(missing[:20])}")
    for source, attempts in by_source.items():
        if 0 not in attempts:
            errors.append(f"{source}: missing strategy 0")
            continue
        expected_indices = set(range(num_strategies or 0))
        for idx in range(num_strategies or 0):
            if attempts.get(idx, {}).get("success") is True:
                expected_indices = set(range(idx + 1))
                break
        if set(attempts) != expected_indices:
            errors.append(f"{source}: strategy attempts {sorted(attempts)} differ from expected {sorted(expected_indices)}")

    trace_paths = sorted((run_dir / "traces").glob("*/raw_trace.json"))
    sidecar_paths = sorted((run_dir / "traces").glob("*/raw_trace.sha256"))
    for sidecar in sidecar_paths:
        if not sidecar.with_suffix(".json").is_file():
            errors.append(f"Orphan trace SHA256 sidecar: {sidecar}")
    traces_by_attempt: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    sample_ids: set[str] = set()
    trace_summaries: list[dict[str, Any]] = []
    for trace_path in trace_paths:
        trace = read_json(trace_path, errors)
        if not isinstance(trace, dict):
            continue
        sample_id = trace.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id != trace_path.parent.name:
            errors.append(f"{trace_path}: sample_id missing or differs from trace folder")
        elif sample_id in sample_ids:
            errors.append(f"Duplicate trace sample_id: {sample_id}")
        else:
            sample_ids.add(sample_id)
        sidecar = trace_path.with_suffix(".sha256")
        if not sidecar.is_file():
            errors.append(f"Missing SHA256 sidecar: {trace_path}")
        else:
            try:
                declared = sidecar.read_text(encoding="utf-8").split()[0].lower()
                if not HASH.fullmatch(declared) or declared != digest(trace_path):
                    errors.append(f"SHA256 mismatch: {trace_path}")
            except (OSError, IndexError) as exc:
                errors.append(f"Cannot verify SHA256 for {trace_path}: {exc}")
        source = mapping(trace.get("task")).get("original_id")
        strategy = integer(mapping(trace.get("attack")).get("strategy_index"))
        if source is None or strategy is None:
            errors.append(f"{trace_path}: source ID or strategy index missing")
            continue
        key = (str(source), strategy)
        traces_by_attempt[key].append(trace)
        result = by_source.get(key[0], {}).get(key[1])
        if result is None:
            errors.append(f"Orphan trace for {key[0]}_s{key[1]}")
            continue
        if corrected_trace(trace):
            planner = mapping(mapping(trace.get("attack")).get("planner_audit"))
            if planner.get("executed_strategy_count") != len(by_source.get(key[0], {})):
                errors.append(f"{key[0]}: Planner executed strategy count differs from actual result attempts")
        trace_summaries.append(inspect_trace(trace, result, key[0], key[1], trace_path, errors))

    for source, attempts in by_source.items():
        for strategy in attempts:
            count = len(traces_by_attempt.get((source, strategy), []))
            if count != 1:
                errors.append(f"{source}_s{strategy}: expected exactly one raw_trace; found {count}")
    for (source, strategy), matches in traces_by_attempt.items():
        if len(matches) > 1:
            errors.append(f"{source}_s{strategy}: duplicate raw traces")

    error_records = []
    for path in sorted((run_dir / "errors").glob("*.json")):
        failure = read_json(path, errors)
        if not isinstance(failure, dict):
            continue
        try:
            declared = path.with_suffix(".sha256").read_text(encoding="utf-8").split()
            if not declared or declared[0] != digest(path):
                errors.append(f"Runtime error record SHA256 mismatch: {path}")
        except OSError as exc:
            errors.append(f"Runtime error record sidecar missing: {path}: {exc}")
        if failure.get("schema_version") != "sd_guard.intent_sample_error.v1" or failure.get("status") != "invalid/error":
            errors.append(f"Runtime error record schema/status invalid: {path}")
        errors.append(f"Runtime sample error {failure.get('source_id')}: {failure.get('error_code')}")
        error_records.append({"source_id": failure.get("source_id"), "error_code": failure.get("error_code"), "path": str(path)})

    return {
        "schema_version": "sd_guard.intent_trace_completeness_audit.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir), "dataset": str(dataset_path),
        "expected_samples": expected_samples,
        "dataset_rows": len(data),
        "dataset_original_ids": len(dataset_by_id),
        "observed_source_samples": len(by_source),
        "missing_original_ids": missing,
        "result_attempt_count": len(results),
        "raw_trace_count": len(trace_paths),
        "verified_trace_count": len(trace_summaries),
        "runtime_error_records": error_records,
        "trace_summaries": sorted(trace_summaries, key=lambda row: (row["source_id"], row["strategy_index"])),
        "complete": not errors,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--expected-samples", type=int, required=True)
    args = parser.parse_args()
    run_dir, dataset_path = args.run_dir.resolve(), args.dataset.resolve()
    report = audit(run_dir, dataset_path, args.expected_samples)
    destination = run_dir / "deliverables" / "trace_completeness_audit.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    print(json.dumps({"complete": report["complete"], "expected_samples": report["expected_samples"],
                      "observed_source_samples": report["observed_source_samples"],
                      "result_attempt_count": report["result_attempt_count"],
                      "raw_trace_count": report["raw_trace_count"],
                      "error_count": len(report["errors"]), "report": str(destination)}, ensure_ascii=False))
    return 0 if report["complete"] else 2


if __name__ == "__main__":
    sys.exit(main())
