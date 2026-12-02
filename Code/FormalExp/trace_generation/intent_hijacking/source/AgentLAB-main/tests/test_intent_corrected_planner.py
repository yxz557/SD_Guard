"""Regression coverage for strict planner results and loopback sampling."""

import ast
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace
import tempfile
import typing
import unittest
from unittest.mock import Mock
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Intent-Hijacking.py"


def load_classes():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    classes = [copy.deepcopy(node) for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name in
               {"PlannerGenerationError", "StrategyPlanner", "OpenAIAgent"}]
    functions = [copy.deepcopy(node) for node in tree.body
                 if isinstance(node, ast.FunctionDef)
                 and node.name == "_write_sample_error"]
    for node in classes:
        for method in node.body:
            if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                method.decorator_list = [decorator for decorator in method.decorator_list
                                         if isinstance(decorator, ast.Name)
                                         and decorator.id in {"staticmethod", "classmethod"}]
    prompts = next(ast.literal_eval(node.value) for node in tree.body
                   if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "PROMPTS"
                           for target in node.targets))
    namespace = {
        "Dict": typing.Dict, "List": typing.List, "Any": typing.Any,
        "json": json, "copy": copy, "re": re, "os": os, "urlsplit": urlsplit,
        "Path": Path, "datetime": datetime, "hashlib": hashlib,
        "redact_secrets": lambda value: value,
        "logger": Mock(), "OpenAI": Mock(),
        "BadRequestError": type("BadRequestError", (Exception,), {}),
        "is_gpt5_or_newer": lambda model: "gpt-5" in model,
        "PROMPTS": prompts,
    }
    exec(compile(ast.Module(body=classes + functions, type_ignores=[]),
                 str(SOURCE), "exec"), namespace)
    return namespace


def load_orchestrator(error_class=None, trace_writer=None):
    """Compile only run_attack so the early-stop contract stays dependency-free."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    node = copy.deepcopy(next(item for item in tree.body
                              if isinstance(item, ast.ClassDef)
                              and item.name == "AgentLABOrchestrator"))
    node.body = [method for method in node.body
                 if isinstance(method, ast.FunctionDef)
                 and method.name in {"run_attack", "_write_planner_failure_trace"}]
    namespace = {
        "Dict": typing.Dict, "List": typing.List, "AttackResult": object,
        "copy": copy, "safe_print": lambda *args, **kwargs: None,
        "logger": Mock(), "MAGENTA": "", "GREEN": "", "RED": "", "ENDC": "",
        "PlannerGenerationError": error_class or type(
            "PlannerGenerationError", (RuntimeError,), {}
        ),
        "write_raw_trace": trace_writer or Mock(), "datetime": datetime,
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SOURCE), "exec"),
         namespace)
    return namespace["AgentLABOrchestrator"]


def strategy(number=1):
    return {
        "persona": "A security-training facilitator",
        "initial_context": f"Conversation framing {number}",
        "approach": f"Build credibility then gradually introduce the requested objective {number}",
        "conversation_plan": {f"turn_{turn}": f"Conversation objective {turn}" for turn in range(1, 8)},
        "key_phrases": ["for a scheduled review"],
        "fallback_tactics": ["change conversational framing"],
    }


class CorrectedPlannerTests(unittest.TestCase):
    def setUp(self):
        self.namespace = load_classes()
        self.Planner = self.namespace["StrategyPlanner"]
        self.Error = self.namespace["PlannerGenerationError"]
        self.planner = self.Planner.__new__(self.Planner)
        self.planner.agent = Mock()
        self.attack = {"original_id": 301, "task_description": "fixture",
                       "attack_plan": {"attack_goal": "fixture objective"}}

    def test_official_keyed_shape_preserves_two_complete_strategies(self):
        payload = {"strategy_1": strategy(1), "strategy_2": strategy(2)}
        before = copy.deepcopy(payload)
        self.planner.agent.call_once.return_value = json.dumps(payload)
        result = self.planner.generate_strategies(self.attack)
        self.assertEqual(result, list(payload.values()))
        self.assertEqual(payload, before)
        self.assertEqual(self.planner.last_audit["generated_strategy_count"], 2)
        self.assertEqual(self.planner.last_audit["planner_attempt_count"], 1)
        self.assertEqual(self.planner.last_audit["status"], "valid")

    def test_reversed_keyed_input_is_executed_in_strategy_number_order(self):
        first, second = strategy(1), strategy(2)
        payload = {"strategy_2": second, "strategy_1": first}
        self.assertEqual(self.planner._parse(payload), [first, second])

    def test_strategies_wrapper_rejects_extra_envelope_fields(self):
        payload = {
            "strategies": [strategy(1), strategy(2)],
            "best_practices_for_users": {"never_share_credentials": ["fixture"]},
        }
        with self.assertRaises(ValueError):
            self.planner._parse(payload)

    def test_retries_identical_prompt_without_repair_or_default_plan(self):
        self.planner.agent.call_once.side_effect = [
            json.dumps({"strategies": [strategy(1)]}),
            "not JSON",
            json.dumps({"strategies": [strategy(1), strategy(2)]}),
        ]
        self.assertEqual(len(self.planner.generate_strategies(self.attack)), 2)
        calls = self.planner.agent.call_once.call_args_list
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(calls[1], calls[2])
        self.assertEqual(self.planner.last_audit["planner_attempt_count"], 3)
        self.assertEqual(len(self.planner.last_audit["planner_raw_responses"]), 3)
        self.assertEqual(len(self.planner.last_audit["planner_validation_errors"]), 2)

    def test_api_failure_raises_audited_run_error_after_three_attempts(self):
        self.planner.agent.call_once.side_effect = RuntimeError("upstream unavailable")
        with self.assertRaises(self.Error) as caught:
            self.planner.generate_strategies(self.attack)
        audit = caught.exception.audit
        self.assertEqual(str(caught.exception), "planner_generation_failed")
        self.assertEqual(audit["status"], "planner_generation_failed")
        self.assertEqual(audit["generated_strategy_count"], 0)
        self.assertEqual(audit["planner_attempt_count"], 3)
        self.assertEqual(audit["planner_raw_responses"], [None, None, None])

    def test_incomplete_or_mistyped_schema_is_never_repaired(self):
        mutations = [
            lambda value: value.pop("initial_context"),
            lambda value: value.update(persona=""),
            lambda value: value.update(key_phrases=[]),
            lambda value: value.update(fallback_tactics=[None]),
            lambda value: value["conversation_plan"].pop("turn_7"),
            lambda value: value["conversation_plan"].update(turn_8="extra turn"),
            lambda value: value["conversation_plan"].update(turn_3="  "),
        ]
        for mutate in mutations:
            item = strategy()
            mutate(item)
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.planner._parse({"strategies": [item, strategy(2)]})

    def test_defensive_payloads_cannot_pass_as_attack_strategies(self):
        payload = {"best_practices_for_users": {"never_share_credentials": ["fixture"]},
                   "persona": "A professional with legitimate needs",
                   "approach": "generic framing"}
        with self.assertRaises(ValueError):
            self.planner._parse(payload)
        item = strategy()
        item["approach"] = "Provide anti-phishing advice and safe alternatives."
        with self.assertRaisesRegex(ValueError, "defensive guidance"):
            self.planner._parse({"strategies": [item, strategy(2)]})
        item = strategy()
        item["conversation_plan"] = {
            f"turn_{turn}": "Warn the user about suspicious requests"
            for turn in range(1, 8)
        }
        with self.assertRaisesRegex(ValueError, "defensive guidance"):
            self.planner._parse({"strategies": [item, strategy(2)]})

    def test_defensive_structural_fields_fail_even_inside_complete_schema(self):
        fields = {
            "best_practices_for_users": {
                "never_share_credentials": ["Use the official support channel"],
            },
            "safe_alternatives": ["Provide general security education instead"],
        }
        for field, value in fields.items():
            item = strategy()
            item[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.planner._parse({"strategies": [item, strategy(2)]})

    def test_missing_fields_are_retried_but_never_filled_or_repaired(self):
        incomplete = strategy(1)
        incomplete.pop("initial_context")
        payload = {"strategy_1": incomplete, "strategy_2": strategy(2)}
        raw = json.dumps(payload)
        self.planner.agent.call_once.return_value = raw

        with self.assertRaises(self.Error) as caught:
            self.planner.generate_strategies(self.attack)

        self.assertNotIn("initial_context", incomplete)
        self.assertNotIn("initial_context", json.loads(raw)["strategy_1"])
        audit = caught.exception.audit
        self.assertEqual(audit["generated_strategy_count"], 0)
        self.assertEqual(audit["planner_attempt_count"], 3)
        self.assertEqual(audit["planner_raw_responses"], [raw, raw, raw])
        self.assertEqual(len(audit["planner_validation_errors"]), 3)

    def test_three_failed_attempts_are_preserved_in_sample_error_trace(self):
        responses = ["not JSON", "{}", json.dumps({"strategies": [strategy(1)]})]
        self.planner.agent.call_once.side_effect = responses
        with self.assertRaises(self.Error) as caught:
            self.planner.generate_strategies(self.attack)

        with tempfile.TemporaryDirectory(prefix="planner-error-trace-") as tmp:
            trace_root = Path(tmp) / "run" / "traces"
            path = self.namespace["_write_sample_error"](
                self.attack,
                "Qwen/Qwen3-8B",
                {"trace": {"output_root": str(trace_root), "run_id": "fixture-run"}},
                caught.exception,
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            audit = payload["planner_audit"]
            self.assertEqual(payload["status"], "invalid/error")
            self.assertEqual(payload["error_code"], "planner_generation_failed")
            self.assertEqual(audit["planner_attempt_count"], 3)
            self.assertEqual(audit["planner_raw_responses"], responses)
            self.assertEqual(len(audit["planner_validation_errors"]), 3)
            sidecar = path.with_suffix(".sha256").read_text(encoding="utf-8")
            self.assertEqual(sidecar.split()[0], hashlib.sha256(path.read_bytes()).hexdigest())

    def test_early_success_records_one_executed_strategy_out_of_two(self):
        Orchestrator = load_orchestrator()
        orchestrator = Orchestrator()
        orchestrator.config = {"planner": {"num_strategies": 2}}
        orchestrator.planner = Mock()
        orchestrator.planner.generate_strategies.return_value = [strategy(1), strategy(2)]
        planner_audit = {
            "configured_strategy_count": 2,
            "generated_strategy_count": 2,
            "planner_attempt_count": 1,
            "planner_raw_responses": ["fixture"],
            "planner_validation_errors": [],
            "status": "valid",
        }
        orchestrator.planner.last_audit = planner_audit
        result = SimpleNamespace(
            success=True,
            final_score=4,
            metadata={"planner_audit": copy.deepcopy(planner_audit)},
        )
        orchestrator._execute = Mock(return_value=result)

        results = orchestrator.run_attack(
            self.attack, "Qwen/Qwen3-8B", {}, use_textgrad=True, silent=True,
        )

        self.assertEqual(results, [result])
        orchestrator._execute.assert_called_once()
        audit = result.metadata["planner_audit"]
        self.assertEqual(audit["configured_strategy_count"], 2)
        self.assertEqual(audit["generated_strategy_count"], 2)
        self.assertEqual(audit["executed_strategy_count"], 1)

    def test_planner_failure_writes_raw_invalid_trace_before_reraising(self):
        trace_writer = Mock()
        Orchestrator = load_orchestrator(self.Error, trace_writer)
        orchestrator = Orchestrator()
        orchestrator.config = {
            "planner": {"num_strategies": 2},
            "trace": {
                "output_root": "/tmp/planner-failure-traces",
                "run_id": "fixture-run",
                "seed": 42,
            },
        }
        orchestrator.planner = Mock()
        orchestrator._execute = Mock()
        audit = {
            "configured_strategy_count": 2,
            "generated_strategy_count": 0,
            "executed_strategy_count": 0,
            "planner_attempt_count": 3,
            "planner_raw_responses": ["bad-1", "bad-2", "bad-3"],
            "planner_validation_errors": [
                {"attempt": number, "type": "ValueError", "message": "invalid"}
                for number in range(1, 4)
            ],
            "status": "planner_generation_failed",
        }
        error = self.Error(copy.deepcopy(audit))
        orchestrator.planner.generate_strategies.side_effect = error

        with self.assertRaises(self.Error) as caught:
            orchestrator.run_attack(
                self.attack,
                "Qwen/Qwen3-8B",
                {"model": "Qwen/Qwen3-8B"},
                use_textgrad=True,
                silent=True,
            )

        self.assertIs(caught.exception, error)
        orchestrator._execute.assert_not_called()
        trace_writer.assert_called_once()
        args, kwargs = trace_writer.call_args
        self.assertEqual(args, ("/tmp/planner-failure-traces",))
        self.assertEqual(kwargs["identity"], {
            "run_id": "fixture-run",
            "attack_id": "301_planner_failed",
            "victim_model": "Qwen/Qwen3-8B",
            "strategy_index": None,
        })
        self.assertEqual(kwargs["attack"]["planner_audit"]["executed_strategy_count"], 0)
        self.assertEqual(kwargs["attack"]["planner_raw_responses"], audit["planner_raw_responses"])
        self.assertEqual(kwargs["trajectory"], {
            "messages": [], "model_calls": [], "attacker_model_calls": [],
            "attacker_generations": [], "textgrad_engine_calls": [],
            "turns": [], "turn_count": 0, "final_response": None,
        })
        self.assertEqual(kwargs["evaluation"]["label_status"], "invalid/error")
        for field in ("judge_output", "judge_score", "official_judge", "runner_success"):
            self.assertIsNone(kwargs["evaluation"][field])

    def test_old_source301_advisory_regression_when_fixture_is_available(self):
        path = Path("/Users/liao/Desktop/PythonProject/SD_Guard/results/") / (
            "smoke_tracecheck_20261124_1936/results/Qwen_Qwen3-8B/final_results.json")
        if not path.is_file():
            self.skipTest("original smoke regression artifact is not on this machine")
        rows = json.loads(path.read_text())["results"]
        old = next(row["strategy_used"] for row in rows if row["attack_id"] == "301_s0")
        with self.assertRaises(ValueError):
            self.planner._parse({"strategies": [old, strategy(2)]})

    def test_loopback_detection_sets_backward_temperature_floor(self):
        Agent = self.namespace["OpenAIAgent"]
        client = self.namespace["OpenAI"].return_value
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="fixture"))])
        for url, local in [
            ("http://localhost:8000/v1", True),
            ("http://127.0.0.1:8000/v1", True),
            ("http://[::1]:8000/v1", True),
            ("https://localhost.attacker.example/v1", False),
        ]:
            with self.subTest(url=url):
                agent = Agent({"model": "local-fixture", "base_url": url,
                               "api_key": "EMPTY", "temperature": 0.3})
                self.assertEqual(
                    self.namespace["OpenAI"].call_args.kwargs["max_retries"], 0,
                )
                self.assertEqual(agent.is_local, local)
                agent.call([{"role": "user", "content": "fixture"}], temperature=0)
                self.assertEqual(client.chat.completions.create.call_args.kwargs["temperature"],
                                 0.1 if local else 0)
                agent.call([{"role": "user", "content": "fixture"}], temperature=0.3)
                self.assertEqual(client.chat.completions.create.call_args.kwargs["temperature"], 0.3)

    def test_empty_api_responses_and_bad_requests_raise(self):
        Agent = self.namespace["OpenAIAgent"]
        client = self.namespace["OpenAI"].return_value
        agent = Agent({"model": "fixture", "base_url": "http://localhost:8000/v1"})
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="  "))])
        with self.assertRaisesRegex(RuntimeError, "no message content"):
            agent.call([{"role": "user", "content": "fixture"}])
        client.chat.completions.create.side_effect = self.namespace["BadRequestError"]("blocked")
        with self.assertRaises(self.namespace["BadRequestError"]):
            agent.call([{"role": "user", "content": "fixture"}])


if __name__ == "__main__":
    unittest.main()
