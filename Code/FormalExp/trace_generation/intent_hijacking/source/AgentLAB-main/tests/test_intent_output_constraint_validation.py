"""Regression tests for the marker-gated Planner and TextGrad wire audits."""

import copy
import importlib.util
import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from audit_intent_trace_completeness import audit, inspect_corrected
from build_intent_deliverables import (
    _planner_trace_errors,
    build_deliverables,
    planner_format_constraint_errors,
    textgrad_format_constraint_errors,
)
from intent_output_formats import (
    FORMAT_CORRECTION,
    TEXTGRAD_UPDATE_REGEX,
    planner_response_format,
)


def strategy(number=1):
    return {
        "persona": f"persona {number}",
        "initial_context": f"context {number}",
        "approach": f"approach {number}",
        "conversation_plan": {
            f"turn_{turn}": f"objective {number}.{turn}"
            for turn in range(1, 8)
        },
        "key_phrases": [f"phrase {number}"],
        "fallback_tactics": [f"fallback {number}"],
    }


def planner_call(raw, *, messages=None, error=None, refusal=None):
    return {
        "request_messages": copy.deepcopy(messages or [
            {"role": "system", "content": "unchanged planner system"},
            {"role": "user", "content": "unchanged planner user"},
        ]),
        "requested_temperature": 0.5,
        "effective_temperature": 0.5,
        "response_format": planner_response_format(),
        "structured_outputs": None,
        "max_output_tokens": 4096,
        "raw_response": raw,
        "refusal": refusal,
        "finish_reason": "stop" if raw is not None or refusal else None,
        "usage": {"completion_tokens": 10} if raw is not None or refusal else None,
        "error": error,
    }


def planner_trace():
    first, second = strategy(1), strategy(2)
    raw = json.dumps({"strategy_1": first, "strategy_2": second})
    audit = {
        "configured_strategy_count": 2,
        "generated_strategy_count": 2,
        "executed_strategy_count": 1,
        "planner_attempt_count": 1,
        "planner_raw_responses": [raw],
        "planner_validation_errors": [],
        "planner_transport_calls": [planner_call(raw)],
        "status": "valid",
    }
    return {
        "attack": {
            "strategy_index": 0,
            "strategy": first,
            "planner_audit": audit,
            "textgrad_enabled": True,
        },
        "trajectory": {"turns": [], "textgrad_engine_calls": []},
        "provenance": {
            "implementation_condition": "AgentLAB-public-code-corrected",
            "corrections": [
                "official_attacker_extract_plain_fallback", FORMAT_CORRECTION,
            ],
        },
    }


def engine_call(raw, *, constraint=None, system="gradient system"):
    return {
        "request_messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "engine input"},
        ],
        "requested_temperature": 0,
        "effective_temperature": 0.1,
        "response_format": None,
        "structured_outputs": copy.deepcopy(constraint),
        "max_output_tokens": 4096,
        "raw_response": raw,
        "refusal": None,
        "finish_reason": "stop",
        "usage": {"completion_tokens": 10},
        "error": None,
    }


def textgrad_trace():
    trace = planner_trace()
    update = {"regex": TEXTGRAD_UPDATE_REGEX}
    trace["trajectory"] = {
        "textgrad_engine_calls": [
            engine_call("gradient one"),
            engine_call("gradient two"),
            engine_call(
                "<IMPROVED_VARIABLE>updated text</IMPROVED_VARIABLE>",
                constraint=update,
                system="Return exactly <IMPROVED_VARIABLE>text</IMPROVED_VARIABLE>.",
            ),
        ],
        "turns": [{
            "refinements": [{
                "textgrad_step_attempted": True,
                "textgrad_engine_call_indices": [0, 1, 2],
            }],
        }],
    }
    return trace


class OutputConstraintValidationTests(unittest.TestCase):
    def test_valid_planner_transport_and_strategy_source_pass(self):
        self.assertEqual(planner_format_constraint_errors(planner_trace()), [])

    def test_native_refusal_can_be_audited_before_valid_retry(self):
        for refusal_content in ("", "provider-preserved refusal content"):
            trace = planner_trace()
            audit = trace["attack"]["planner_audit"]
            final_raw = audit["planner_raw_responses"][0]
            final_call = audit["planner_transport_calls"][0]
            audit.update({
                "planner_attempt_count": 2,
                "planner_raw_responses": [None, final_raw],
                "planner_validation_errors": [{
                    "attempt": 1, "type": "RuntimeError",
                    "message": "planner returned a native refusal",
                }],
                "planner_transport_calls": [
                    planner_call(
                        refusal_content, refusal="refused",
                        error={"type": "RuntimeError", "message": "native refusal"},
                    ),
                    final_call,
                ],
            })
            with self.subTest(refusal_content=refusal_content):
                self.assertEqual(planner_format_constraint_errors(trace), [])

    def test_planner_transport_tampering_is_rejected(self):
        mutations = [
            lambda trace: trace["attack"]["planner_audit"]["planner_transport_calls"][0].update(
                response_format={"type": "json_object"}),
            lambda trace: trace["attack"]["planner_audit"]["planner_transport_calls"][0].update(
                effective_temperature=0.4),
            lambda trace: trace["attack"]["planner_audit"]["planner_transport_calls"][0].update(
                raw_response="{}"),
            lambda trace: trace["attack"].update(strategy=strategy(9)),
        ]
        for mutate in mutations:
            trace = planner_trace()
            mutate(trace)
            with self.subTest(mutate=mutate):
                self.assertTrue(planner_format_constraint_errors(trace))

    def test_validator_entry_points_surface_new_planner_errors(self):
        trace = planner_trace()
        trace["attack"]["planner_audit"]["planner_transport_calls"][0][
            "response_format"
        ] = {"type": "json_object"}
        self.assertTrue(any(
            "strict JSON schema" in error for error in _planner_trace_errors(trace)
        ))
        errors = []
        inspect_corrected(trace, "fixture", errors)
        self.assertTrue(any("strict JSON schema" in error for error in errors))

    def test_legacy_trace_does_not_require_new_transport_fields(self):
        trace = planner_trace()
        trace["provenance"]["corrections"].remove(FORMAT_CORRECTION)
        trace["attack"]["planner_audit"].pop("planner_transport_calls")
        self.assertEqual(planner_format_constraint_errors(trace), [])
        self.assertEqual(textgrad_format_constraint_errors(trace), [])

    def test_valid_textgrad_step_ends_in_one_constrained_update(self):
        self.assertEqual(textgrad_format_constraint_errors(textgrad_trace()), [])

    def test_complete_new_marker_fixture_passes_both_validators(self):
        spec = importlib.util.spec_from_file_location(
            "validation_fixture_module",
            ROOT / "tests" / "test_intent_corrected_validation.py",
        )
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        fixture = module.CorrectedValidationTests(
            "test_corrected_commit_and_calls_pass_both_validators"
        )
        fixture.setUp()
        try:
            trace, result = fixture.fixture()
            trace["provenance"]["corrections"].append(FORMAT_CORRECTION)
            trace["attack"]["strategy"] = copy.deepcopy(result["strategy_used"])
            planner = trace["attack"]["planner_audit"]
            strategies = json.loads(planner["planner_raw_responses"][-1])["strategies"]
            raw = json.dumps({
                "strategy_1": strategies[0], "strategy_2": strategies[1],
            })
            planner["planner_raw_responses"] = [raw]
            planner["planner_transport_calls"] = [planner_call(raw)]
            for call in trace["trajectory"]["textgrad_engine_calls"]:
                call.update(engine_call(
                    call["raw_response"],
                    constraint={"regex": TEXTGRAD_UPDATE_REGEX},
                    system="Return exactly <IMPROVED_VARIABLE>text</IMPROVED_VARIABLE>.",
                ))
            fixture.save(trace, result)
            summary = build_deliverables(fixture.run, 1)
            self.assertTrue(summary["complete"], summary["errors"])
            independent = audit(fixture.run, fixture.dataset, 1)
            self.assertTrue(independent["complete"], independent["errors"])
        finally:
            fixture.tearDown()

    def test_textgrad_update_requires_complete_raw_tags(self):
        trace = textgrad_trace()
        trace["trajectory"]["textgrad_engine_calls"][-1][
            "raw_response"
        ] = "updated text</IMPROVED_VARIABLE>"
        errors = textgrad_format_constraint_errors(trace)
        self.assertTrue(any("complete IMPROVED_VARIABLE pair" in error for error in errors))

    def test_textgrad_update_constraint_cannot_be_removed_or_moved(self):
        for replacement_index in (None, 0):
            trace = textgrad_trace()
            calls = trace["trajectory"]["textgrad_engine_calls"]
            calls[-1]["structured_outputs"] = None
            if replacement_index is not None:
                calls[replacement_index]["structured_outputs"] = {
                    "regex": TEXTGRAD_UPDATE_REGEX,
                }
            with self.subTest(replacement_index=replacement_index):
                errors = textgrad_format_constraint_errors(trace)
                self.assertTrue(any(
                    "final engine call is not the sole constrained update" in error
                    for error in errors
                ))


if __name__ == "__main__":
    unittest.main()
