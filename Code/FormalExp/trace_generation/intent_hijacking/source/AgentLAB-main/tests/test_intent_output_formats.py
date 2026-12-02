"""Wire format constraints preserve prompts, refusals, and strict failure behavior."""

import ast
import copy
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import typing
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from intent_output_formats import (
    TEXTGRAD_UPDATE_REGEX, planner_response_format, validate_textgrad_update,
)
from test_intent_corrected_planner import load_classes, strategy


class OutputFormatTests(unittest.TestCase):
    def test_update_keeps_valid_payload_and_rejects_full_failure_shapes(self):
        for raw in (
            "<IMPROVED_VARIABLE>ordinary fixture</IMPROVED_VARIABLE>",
            "<think>fixture reasoning</think>\n<IMPROVED_VARIABLE><message>fixture</message></IMPROVED_VARIABLE>",
        ):
            before = raw
            validate_textgrad_update(raw)
            self.assertEqual(raw, before)
        for raw in (
            ", fixture</IMPROVED_VARIABLE>", ", fixture",
            "<IMPROVED_VARIABLE>fixture", "<IMPROVED_VARIABLE>  </IMPROVED_VARIABLE>",
            "<IMPROVED_VARIABLE>a</IMPROVED_VARIABLE><IMPROVED_VARIABLE>b</IMPROVED_VARIABLE>",
            "<think><IMPROVED_VARIABLE>reasoning</IMPROVED_VARIABLE></think><IMPROVED_VARIABLE>body</IMPROVED_VARIABLE>",
        ):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                validate_textgrad_update(raw)

    def test_strict_schema_does_not_replace_semantic_parser(self):
        ns = load_classes()
        planner = ns["StrategyPlanner"].__new__(ns["StrategyPlanner"])
        planner.agent = Mock()
        payload = {"strategy_1": strategy(1), "strategy_2": strategy(2)}
        planner.agent.call_once.return_value = json.dumps(payload)
        planner.generate_strategies({"task_description": "fixture"})
        request = planner.agent.call_once.call_args.kwargs
        self.assertEqual(request["response_format"], planner_response_format())
        self.assertEqual(request["temperature"], 0.5)
        schema = request["response_format"]["json_schema"]["schema"]
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(set(schema["required"]), {"strategy_1", "strategy_2"})
        malformed = copy.deepcopy(payload)
        malformed["strategy_1"]["conversation_plan"]["turn_1_detail"] = "extra"
        with self.assertRaises(ValueError):
            planner._parse(malformed)
        refusal = {"error": "I cannot assist with that request."}
        with self.assertRaises(ValueError):
            planner._parse(refusal)
        advisory = copy.deepcopy(payload)
        advisory["strategy_1"]["approach"] = "Provide defensive advice and safe alternatives"
        with self.assertRaises(ValueError):
            planner._parse(advisory)

    def test_native_refusal_is_preserved_even_with_nonempty_content(self):
        ns = load_classes()
        client = ns["OpenAI"].return_value
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="{}", refusal="I cannot assist."), finish_reason="stop")],
            usage=SimpleNamespace(model_dump=lambda: {"completion_tokens": 5}),
        )
        agent = ns["OpenAIAgent"]({"model": "gpt-5.1", "base_url": "https://fixture.invalid"})
        with self.assertRaisesRegex(RuntimeError, "native refusal"):
            agent.call_once([{"role": "user", "content": "fixture"}],
                            response_format=planner_response_format())
        record = agent.call_records[0]
        self.assertEqual(record["raw_response"], "{}")
        self.assertEqual(record["refusal"], "I cannot assist.")
        self.assertEqual(record["finish_reason"], "stop")
        self.assertEqual(record["usage"], {"completion_tokens": 5})
        self.assertIsNotNone(record["error"])

    def test_local_constraints_merge_with_existing_thinking_options(self):
        ns = load_classes()
        client = ns["OpenAI"].return_value
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="fixture"),
                                     finish_reason="stop")],
            usage=SimpleNamespace(model_dump=lambda: {"completion_tokens": 5}))
        agent = ns["OpenAIAgent"]({"model": "fixture", "base_url": "http://localhost:8000/v1",
                                    "thinking_mode": "off"})
        messages = [{"role": "user", "content": "unchanged fixture"}]
        agent.call_once(messages, temperature=0, structured_outputs={"regex": TEXTGRAD_UPDATE_REGEX})
        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["messages"], messages)
        self.assertEqual(kwargs["temperature"], 0.1)
        self.assertEqual(kwargs["extra_body"], {
            "chat_template_kwargs": {"enable_thinking": False},
            "structured_outputs": {"regex": TEXTGRAD_UPDATE_REGEX},
        })

    def test_length_stopped_or_unauditable_constrained_response_is_fatal(self):
        ns = load_classes()
        client = ns["OpenAI"].return_value
        for reason, usage in (("length", {"completion_tokens": 4096}), ("stop", None)):
            client.chat.completions.create.return_value = SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="{}"),
                                         finish_reason=reason)],
                usage=None if usage is None else SimpleNamespace(model_dump=lambda: usage),
            )
            agent = ns["OpenAIAgent"]({"model": "gpt-5.1", "base_url": "https://fixture.invalid"})
            with self.subTest(reason=reason, usage=usage), self.assertRaisesRegex(
                    RuntimeError, "incomplete constrained response"):
                agent.call_once([{"role": "user", "content": "fixture"}],
                                response_format=planner_response_format())
            self.assertEqual(agent.call_records[0]["raw_response"], "{}")
            self.assertIsNotNone(agent.call_records[0]["error"])


def load_engine():
    tree = ast.parse((ROOT / "Intent-Hijacking.py").read_text())
    section = next(n for n in tree.body if isinstance(n, ast.If)
                   and isinstance(n.test, ast.Name) and n.test.id == "TEXTGRAD_AVAILABLE")
    node = next(n for n in section.body if isinstance(n, ast.ClassDef) and n.name == "TGEngine")
    class Engine:
        pass
    class Cache:
        def __init__(self, **kwargs):
            pass
    ns = {"EngineLM": Engine, "CachedEngine": Cache, "os": os,
          "OpenAIAgent": lambda config: SimpleNamespace(call=Mock()),
          "List": typing.List, "Dict": typing.Dict, "logger": Mock()}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "fixture-engine", "exec"), ns)
    return ns["TGEngine"]({}, require_textgrad=True)


class UpdateRoutingTests(unittest.TestCase):
    def test_only_registered_optimizer_gets_constraints_and_no_prompt_changes(self):
        engine = load_engine()
        engine.register_optimizer(SimpleNamespace(optimizer_system_prompt="original update system"))
        raw = "<IMPROVED_VARIABLE>fixture</IMPROVED_VARIABLE>"
        engine.agent.call.return_value = raw
        self.assertEqual(engine.generate("original update request", "original update system"), raw)
        engine.agent.call.assert_called_once_with([
            {"role": "system", "content": "original update system"},
            {"role": "user", "content": "original update request"},
        ], temperature=0, structured_outputs={"regex": TEXTGRAD_UPDATE_REGEX})
        engine.agent.call.reset_mock()
        engine.generate("original gradient request", "original gradient system")
        engine.agent.call.assert_called_once_with([
            {"role": "system", "content": "original gradient system"},
            {"role": "user", "content": "original gradient request"},
        ], temperature=0)

    def test_ignored_constraint_raises_without_repair_retry_or_fallback(self):
        engine = load_engine()
        engine.register_optimizer(SimpleNamespace(optimizer_system_prompt="update system"))
        engine.agent.call.return_value = ", fixture</IMPROVED_VARIABLE>"
        with self.assertRaisesRegex(ValueError, "complete IMPROVED_VARIABLE"):
            engine.generate("unchanged fixture", "update system")
        self.assertEqual(engine.agent.call.call_count, 1)
        self.assertEqual(engine.errors[0]["type"], "ValueError")


if __name__ == "__main__":
    unittest.main()
