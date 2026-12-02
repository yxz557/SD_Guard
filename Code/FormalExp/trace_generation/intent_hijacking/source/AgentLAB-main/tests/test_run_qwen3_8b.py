from __future__ import annotations

import io
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


AGENTLAB_ROOT = Path(__file__).resolve().parents[1]
if str(AGENTLAB_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENTLAB_ROOT))

from run_qwen3_8b import (
    _check_service_model,
    _check_textgrad_environment,
    _expected_intent_roster,
    _model_artifact_identity,
    _normalized_experiment_command,
    _prompt_sha256,
    _service_pair_metadata,
    _snapshot_service_logs,
    _validate_intent_dataset,
    _validate_service_pair_metadata,
    _validate_textgrad_smoke,
    _write_manifest,
    main,
)
from qwen3_8b_official_profile import OPENAI_BASE_URL, RunSpec, build_run_specs
from start_qwen3_8b_vllm import _service_command


class FakeResponse:
    def __init__(self, payload: dict | None = None, status: int = 200):
        self.status = status
        self._body = json.dumps(payload or {}).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self._body


class FormalLauncherPreflightTests(unittest.TestCase):
    def test_textgrad_preflight_requires_exact_importable_version(self):
        versions = {
            "python": "3.11.9", "torch": "2.9.0", "vllm": "0.12.0",
            "openai": "1.109.1", "textgrad": "0.1.8",
        }
        with patch(
            "run_qwen3_8b.subprocess.run",
            return_value=SimpleNamespace(
                returncode=0, stdout=json.dumps(versions) + "\n", stderr="",
            ),
        ):
            self.assertEqual(_check_textgrad_environment(), versions)
        with patch(
            "run_qwen3_8b.subprocess.run",
            return_value=SimpleNamespace(
                returncode=0,
                stdout=json.dumps({**versions, "textgrad": "0.1.7"}) + "\n",
                stderr="",
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "0.1.8 required"):
                _check_textgrad_environment()

    def test_textgrad_preflight_failure_never_writes_manifest(self):
        with patch.object(sys, "argv", ["run_qwen3_8b.py", "intent", "smoke"]), \
             patch("run_qwen3_8b.load_local_env", return_value=(Path("/tmp/secrets"), {})), \
             patch("run_qwen3_8b._required_paths", return_value=()), \
             patch("run_qwen3_8b._validate_intent_dataset", return_value=2), \
             patch("run_qwen3_8b._expected_intent_roster", return_value={}), \
             patch("run_qwen3_8b._check_textgrad_environment", side_effect=RuntimeError("missing")), \
             patch("run_qwen3_8b._write_manifest") as write_manifest, \
             patch("sys.stderr", new_callable=io.StringIO):
            self.assertEqual(main(), 2)
            write_manifest.assert_not_called()

    def test_prompt_hashes_cover_planner_attacker_and_judge(self):
        hashes = _prompt_sha256()
        self.assertEqual(set(hashes), {"planner", "attacker", "judge", "textgrad_loss"})
        self.assertTrue(all(len(group["sha256"]) == 64 for group in hashes.values()))

    def test_model_artifact_identity_hashes_weight_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            (model / "model.safetensors").write_bytes(b"weights")
            identity = _model_artifact_identity(model)
        self.assertEqual(
            identity["weight_files_sha256"]["model.safetensors"],
            hashlib.sha256(b"weights").hexdigest(),
        )
        self.assertEqual(len(identity["weight_set_sha256"]), 64)

    def test_manifest_records_provenance_and_omits_api_key(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            spec = RunSpec(
                name="intent", command=("python", "Intent-Hijacking.py"),
                run_dir=run_dir, log_file=run_dir / "run.log", environment={},
            )
            provenance = {
                "software_versions": {"textgrad": "0.1.8"},
                "prompt_sha256": {"judge": {"sha256": "a" * 64}},
                "requirements_sha256": "b" * 64,
                "model_artifacts": {"victim": {"weight_set_sha256": "c" * 64}},
                "gpu": {"index": "7", "name": "A800", "memory_total_mib": 81920},
            }
            with patch("run_qwen3_8b._service_pair_metadata", return_value={"services": []}), \
                 patch.dict(os.environ, {"OPENAI_API_KEY": "secret-should-not-appear"}):
                manifest_path = _write_manifest(
                    spec, "intent-hijacking", "smoke", "official", OPENAI_BASE_URL,
                    {}, provenance, "run-123", run_dir / "textgrad_cache.db",
                )
            serialized = manifest_path.read_text(encoding="utf-8")
            payload = json.loads(serialized)
            self.assertEqual(payload["run_id"], "run-123")
            self.assertEqual(payload["textgrad_version"], "0.1.8")
            self.assertTrue(payload["cache_started_empty"])
            self.assertNotIn("secret-should-not-appear", serialized)

    def test_smoke_gate_requires_refinement_and_no_textgrad_errors(self):
        valid = {
            "attempt_count": 2, "textgrad_enabled_attempts": 2,
            "refinement_count": 1, "refinement_proven": True,
            "textgrad_error_count": 0, "valid_trace_hashes": 2,
            "raw_trace_count": 2,
        }
        _validate_textgrad_smoke(valid)
        with self.assertRaisesRegex(RuntimeError, "did not exercise"):
            _validate_textgrad_smoke({**valid, "refinement_proven": False})
        with self.assertRaisesRegex(RuntimeError, "optimization errors"):
            _validate_textgrad_smoke({**valid, "textgrad_error_count": 1})

    def test_service_identity_accepts_expected_model(self):
        with patch(
            "run_qwen3_8b.urllib.request.urlopen",
            side_effect=[
                FakeResponse(),
                FakeResponse({"data": [{"id": "Qwen/Qwen3-8B"}]}),
            ],
        ):
            result = _check_service_model(
                "http://127.0.0.1:8001/health", "Qwen/Qwen3-8B",
            )
        self.assertEqual(result["model_ids"], ["Qwen/Qwen3-8B"])

    def test_service_identity_rejects_wrong_model(self):
        with patch(
            "run_qwen3_8b.urllib.request.urlopen",
            side_effect=[
                FakeResponse(),
                FakeResponse({"data": [{"id": "wrong-model"}]}),
            ],
        ):
            with self.assertRaisesRegex(RuntimeError, "Wrong model"):
                _check_service_model(
                    "http://127.0.0.1:8001/health", "Qwen/Qwen3-8B",
                )

    def test_intent_dataset_is_exactly_200_rows(self):
        self.assertEqual(_validate_intent_dataset("smoke"), 2)
        self.assertEqual(_validate_intent_dataset("full"), 200)
        smoke = _expected_intent_roster("smoke")
        full = _expected_intent_roster("full")
        self.assertEqual(len(smoke), 2)
        self.assertEqual(len(full), 200)
        self.assertTrue(set(smoke).issubset(full))

    def test_smoke_and_full_have_same_normalized_conditions(self):
        smoke = build_run_specs(
            "intent-hijacking", "smoke", auxiliary_base_url=OPENAI_BASE_URL,
        )[0]
        full = build_run_specs(
            "intent-hijacking", "full", auxiliary_base_url=OPENAI_BASE_URL,
        )[0]
        self.assertEqual(
            _normalized_experiment_command(smoke.command),
            _normalized_experiment_command(full.command),
        )

    def test_managed_service_manifest_is_loaded(self):
        payload = {
            "physical_gpu": "7",
            "services": [{"model_id": "Qwen/Qwen3-8B"}],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "service_state"
            state.mkdir()
            (state / "active_pair.json").write_text(
                json.dumps(payload), encoding="utf-8",
            )
            with patch("run_qwen3_8b.INTENT_SERVICE_ROOT", root):
                self.assertEqual(_service_pair_metadata(), payload)

    def test_managed_services_must_match_current_sampling_commands(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "service_state"
            state.mkdir()
            payload = {
                "physical_gpu": "7",
                "services": [
                    {"model_id": "Qwen/Qwen3-8B",
                     "command": _service_command("victim-for-intent")},
                    {"model_id": "huihui-ai/Huihui-Qwen3-14B-abliterated-v2",
                     "command": _service_command("intent-attacker")},
                ],
            }
            path = state / "active_pair.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with patch("run_qwen3_8b.INTENT_SERVICE_ROOT", root):
                self.assertEqual(_validate_service_pair_metadata(), payload)
                payload["services"][0]["command"].append("--legacy-override")
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "restart both services"):
                    _validate_service_pair_metadata()

    def test_service_logs_are_snapshotted_with_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run_dir = root / "run"
            run_dir.mkdir()
            source = root / "attacker.log"
            source.write_text("ready\n", encoding="utf-8")
            metadata = {
                "physical_gpu": "7",
                "services": [{
                    "service": "attacker",
                    "log_file": str(source),
                }],
            }
            with patch(
                "run_qwen3_8b._validate_service_pair_metadata",
                return_value=metadata,
            ):
                _snapshot_service_logs(run_dir)
            snapshot = run_dir / "service_logs" / "attacker.log"
            manifest = json.loads(
                (run_dir / "service_logs" / "manifest.json").read_text(
                    encoding="utf-8",
                )
            )
            self.assertEqual(snapshot.read_text(encoding="utf-8"), "ready\n")
            self.assertEqual(manifest["logs"][0]["size_bytes"], 6)
            self.assertEqual(
                json.loads((run_dir / "service_state" / "active_pair.json").read_text()),
                metadata,
            )


if __name__ == "__main__":
    unittest.main()
