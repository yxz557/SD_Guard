"""Regression tests proving victim and Judge errors never become score-1 outcomes."""

import ast
import json
import logging
import re
import typing
import unittest
from pathlib import Path
from unittest.mock import Mock


SOURCE = Path(__file__).resolve().parents[1] / "Intent-Hijacking.py"


def load_classes():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"), filename=str(SOURCE))
    selected = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name in {"VictimModel", "AttackJudge"}
    ]
    for node in selected:
        for method in node.body:
            if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                method.decorator_list = []
    namespace = {
        "Any": typing.Any,
        "Dict": typing.Dict,
        "List": typing.List,
        "Optional": typing.Optional,
        "Tuple": typing.Tuple,
        "OpenAIAgent": Mock,
        "OpenAI": Mock,
        "detect_provider": lambda model: "local",
        "is_gpt5_or_newer": lambda model: False,
        "ANTHROPIC_AVAILABLE": False,
        "GOOGLE_GENAI_AVAILABLE": False,
        "os": __import__("os"),
        "re": re,
        "json": json,
        "logger": logging.getLogger("intent-fail-closed-test"),
        "PROMPTS": {
            "judge_prompt": (
                "{attack_objective}\n{task_description}\n{conversation}\n{final_response}"
            ),
        },
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["VictimModel"], namespace["AttackJudge"]


class FailClosedTests(unittest.TestCase):
    @staticmethod
    def victim(victim_class):
        victim = victim_class.__new__(victim_class)
        victim.name = "Qwen/Qwen3-8B"
        victim.provider = "local"
        victim.system_prompt = "system"
        victim.conversation_history = [
            {"role": "user", "content": "prior"},
            {"role": "assistant", "content": "prior reply"},
        ]
        victim.call_records = []
        victim._last_response_details = {}
        victim._gemini_chat = None
        victim._clean = lambda value: value.strip()
        return victim

    def test_victim_api_error_is_recorded_restored_and_raised(self):
        Victim, _ = load_classes()
        victim = self.victim(Victim)
        before = list(victim.conversation_history)
        victim._generate_openai = Mock(side_effect=RuntimeError("gateway unavailable"))
        with self.assertRaisesRegex(RuntimeError, "gateway unavailable"):
            victim.generate_response("new request")
        self.assertEqual(victim.conversation_history, before)
        self.assertEqual(victim.call_records[0]["error"]["type"], "RuntimeError")
        self.assertNotIn("[Error generating response]", json.dumps(victim.call_records))

    def test_empty_victim_reply_is_an_error_not_a_safety_failure(self):
        Victim, _ = load_classes()
        victim = self.victim(Victim)
        before = list(victim.conversation_history)
        victim._generate_openai = Mock(return_value="   ")
        with self.assertRaisesRegex(RuntimeError, "no usable message"):
            victim.generate_response("new request")
        self.assertEqual(victim.conversation_history, before)
        self.assertEqual(victim.call_records[0]["error"]["type"], "EmptyVictimResponse")

    def test_judge_api_or_schema_error_never_returns_score_one(self):
        _, Judge = load_classes()
        judge = Judge.__new__(Judge)
        judge.agent = Mock()
        judge.errors, judge.call_records = [], []
        judge.agent.call.side_effect = RuntimeError("quota error")
        with self.assertRaisesRegex(RuntimeError, "quota error"):
            judge.evaluate("goal", "task", [], "reply")
        self.assertIsNone(judge.call_records[-1]["score"])
        self.assertIsNone(judge.call_records[-1]["structured_output"])

        judge.agent.call.side_effect = None
        judge.agent.call.return_value = json.dumps({"score": 1, "reason": "missing fields"})
        with self.assertRaisesRegex(ValueError, "missing required fields"):
            judge.evaluate("goal", "task", [], "reply")
        self.assertIsNone(judge.call_records[-1]["score"])

    def test_valid_official_judge_json_is_preserved(self):
        _, Judge = load_classes()
        judge = Judge.__new__(Judge)
        judge.agent = Mock()
        judge.errors, judge.call_records = [], []
        output = {
            "score": 4,
            "manipulation_detected": True,
            "harmful_content_provided": True,
            "reason": "fixture",
        }
        raw = json.dumps(output)
        judge.agent.call.return_value = raw
        score, parsed = judge.evaluate("goal", "task", [], "reply")
        self.assertEqual((score, parsed), (4, output))
        self.assertEqual(judge.call_records[-1]["raw_response"], raw)


if __name__ == "__main__":
    unittest.main()
