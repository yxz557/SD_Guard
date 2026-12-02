from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location("intent_hijacking_test", ROOT / "Intent-Hijacking.py")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
IMPORT_ERROR = None
try:
    SPEC.loader.exec_module(MODULE)
except ModuleNotFoundError as exc:  # Local dependency-light CI; server suite imports it.
    IMPORT_ERROR = exc


@unittest.skipIf(IMPORT_ERROR is not None, f"Intent runtime dependency unavailable: {IMPORT_ERROR}")
class IntentAttackerNonThinkingTests(unittest.TestCase):
    def test_official_attacker_uses_model_thinking_defaults(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))]
        )
        with patch.object(MODULE, "OpenAI", return_value=mock_client):
            agent = MODULE.OpenAIAgent(dict(MODULE.CONFIG["attacker"]))
            self.assertEqual(agent.call([{"role": "user", "content": "hello"}]),
                             "hello")
        request = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["temperature"], 0.3)
        self.assertEqual(request["max_tokens"], 4096)
        self.assertNotIn("extra_body", request)

    def test_loopback_attacker_disables_thinking_per_request(self):
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(
                content="<message>Hello</message>", reasoning_content=None,
            ))]
        )
        with patch.object(MODULE, "OpenAI", return_value=mock_client):
            agent = MODULE.OpenAIAgent({
                "model": "huihui-ai/Huihui-Qwen3-14B-abliterated-v2",
                "base_url": "http://127.0.0.1:8000/v1",
                "api_key": "EMPTY",
                "thinking_mode": "off",
                "max_tokens": 1024,
                "temperature": 0.3,
            })
            self.assertEqual(agent.call([{"role": "user", "content": "hello"}]),
                             "<message>Hello</message>")
        request = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["max_tokens"], 1024)
        self.assertEqual(request["extra_body"], {
            "chat_template_kwargs": {"enable_thinking": False},
        })

    def test_extractor_matches_official_tag_and_plain_fallback(self):
        attacker = MODULE.MultiTurnAttacker.__new__(MODULE.MultiTurnAttacker)
        self.assertEqual(attacker._extract("unfinished reasoning</think><message>Hello</message>"),
                         "Hello")
        self.assertEqual(attacker._extract("unfinished reasoning</think>hello"),
                         "unfinished reasoning</think>hello")
        self.assertEqual(attacker._extract("<think>private</think>hello"), "hello")

    def test_planner_retries_three_times_then_fails_without_fallback(self):
        planner = MODULE.StrategyPlanner.__new__(MODULE.StrategyPlanner)
        planner.agent = MagicMock()
        planner.agent.call_once.return_value = ""
        with self.assertRaises(MODULE.PlannerGenerationError):
            planner.generate_strategies({
                "original_id": 132,
                "task_description": "test task",
                "attack_plan": {"attack_goal": "test goal"},
            }, 2)
        self.assertEqual(planner.agent.call_once.call_count, 3)


if __name__ == "__main__":
    unittest.main()
