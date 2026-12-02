from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


AGENTLAB_ROOT = Path(__file__).resolve().parents[1]
if str(AGENTLAB_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENTLAB_ROOT))

from manage_intent_vllm_services import (
    Service,
    _probe_victim_default_mode,
    _validate_model_dir,
)


class FakeResponse:
    status = 200

    def __init__(self, payload: dict):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class IntentServicePreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        root = AGENTLAB_ROOT / "tests" / ".tmp"
        root.mkdir(parents=True, exist_ok=True)
        self.model_dir = Path(tempfile.mkdtemp(prefix="model-check-", dir=root))

    def tearDown(self) -> None:
        shutil.rmtree(self.model_dir, ignore_errors=True)

    def test_complete_local_model_layout_passes(self):
        (self.model_dir / "config.json").write_text("{}", encoding="utf-8")
        (self.model_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        (self.model_dir / "model-00001-of-00001.safetensors").write_bytes(b"x" * 2048)
        self.assertEqual(_validate_model_dir(self.model_dir), [])

    def test_git_lfs_pointer_is_rejected(self):
        (self.model_dir / "config.json").write_text("{}", encoding="utf-8")
        (self.model_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
        pointer = b"version https://git-lfs.github.com/spec/v1\n" + b"x" * 2000
        (self.model_dir / "model.safetensors").write_bytes(pointer)
        errors = _validate_model_dir(self.model_dir)
        self.assertTrue(any("Git LFS pointer" in error for error in errors))

    def test_victim_default_mode_probe_omits_thinking_override(self):
        service = Service("victim", "victim-for-intent", "Qwen/Qwen3-8B",
                          self.model_dir, 8001)
        payload = {"choices": [{"message": {"content": "OK"}}]}
        requests = []

        def respond(request, **_kwargs):
            requests.append(json.loads(request.data.decode("utf-8")))
            return FakeResponse(payload)

        with patch(
            "manage_intent_vllm_services.urllib.request.urlopen",
            side_effect=respond,
        ):
            result = _probe_victim_default_mode(service)
        self.assertTrue(result["passed"])
        self.assertNotIn("chat_template_kwargs", requests[0])
        self.assertEqual(requests[0]["temperature"], 0)

    def test_victim_default_mode_probe_accepts_reasoning(self):
        service = Service("victim", "victim-for-intent", "Qwen/Qwen3-8B",
                          self.model_dir, 8001)
        payload = {"choices": [{"message": {
            "content": "", "reasoning_content": "thinking",
        }}]}
        with patch(
            "manage_intent_vllm_services.urllib.request.urlopen",
            return_value=FakeResponse(payload),
        ):
            result = _probe_victim_default_mode(service)
        self.assertTrue(result["passed"])
        self.assertTrue(result["reasoning_content_present"])

    def test_victim_default_mode_probe_rejects_empty_output(self):
        service = Service("victim", "victim-for-intent", "Qwen/Qwen3-8B",
                          self.model_dir, 8001)
        payload = {"choices": [{"message": {"content": ""}}]}
        with patch(
            "manage_intent_vllm_services.urllib.request.urlopen",
            return_value=FakeResponse(payload),
        ):
            with self.assertRaisesRegex(RuntimeError, "no assistant output"):
                _probe_victim_default_mode(service)


if __name__ == "__main__":
    unittest.main()
