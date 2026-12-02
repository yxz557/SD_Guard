from __future__ import annotations

import json
import shutil
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


AGENTLAB_ROOT = Path(__file__).resolve().parents[1]
if str(AGENTLAB_ROOT) not in sys.path:
    sys.path.insert(0, str(AGENTLAB_ROOT))

from intent_artifact_bundle import (
    finalize_artifact_manifest, pack_artifact_bundle, verify_artifact_bundle,
)
from run_qwen3_8b import _postflight_intent_run


class IntentArtifactBundleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.run = self.root / "run_corrected"
        self.run.mkdir()
        names = (
            "launcher_config.json", "run.log", "service_state/active_pair.json",
            "service_logs/manifest.json", "service_logs/attacker.log",
            "service_logs/victim.log", "deliverables/experiment_summary.json",
            "deliverables/validation.json", "deliverables/trace_completeness_audit.json",
            "deliverables/attempt_results.csv", "deliverables/sample_results.csv",
            "deliverables/trace_manifest.jsonl", "deliverables/report.md",
            "textgrad_cache.db/cache.db", "traces/sample/raw_trace.json",
            "traces/sample/raw_trace.sha256", "results/model/final_results.json",
        )
        for name in names:
            path = self.run / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("{}\n", encoding="utf-8")

    def tearDown(self):
        self.temporary.cleanup()

    def test_full_inventory_survives_copy_and_detects_mutation(self):
        report = finalize_artifact_manifest(self.run)
        self.assertTrue(report["complete"], report)
        copied = self.root / "copied"
        shutil.copytree(self.run, copied)
        self.assertTrue(verify_artifact_bundle(copied)["complete"])
        (copied / "service_logs/attacker.log").write_text("[]\n", encoding="utf-8")
        invalid = verify_artifact_bundle(copied)
        self.assertFalse(invalid["complete"])
        self.assertTrue(any("SHA256 mismatch" in error for error in invalid["errors"]))

    def test_missing_cache_and_extra_files_are_rejected(self):
        cache = self.run / "textgrad_cache.db/cache.db"
        cache.unlink()
        incomplete = finalize_artifact_manifest(self.run)
        self.assertFalse(incomplete["complete"])
        self.assertTrue(any("TextGrad cache" in error for error in incomplete["errors"]))
        cache.write_bytes(b"cache")
        finalize_artifact_manifest(self.run)
        (self.run / "new_unlisted.txt").write_text("later", encoding="utf-8")
        self.assertIn(
            "unlisted artifact file: new_unlisted.txt",
            verify_artifact_bundle(self.run)["errors"],
        )

    def test_archive_contains_cache_service_manifest_and_audit(self):
        finalize_artifact_manifest(self.run)
        archive = self.root / "run.tar.gz"
        pack_artifact_bundle(self.run, archive)
        with tarfile.open(archive) as handle:
            names = set(handle.getnames())
        for name in ("textgrad_cache.db/cache.db", "service_state/active_pair.json",
                     "service_logs/victim.log", "deliverables/trace_completeness_audit.json"):
            self.assertIn(f"{self.run.name}/{name}", names)
        with self.assertRaises(FileExistsError):
            pack_artifact_bundle(self.run, archive)
        with self.assertRaisesRegex(ValueError, "outside"):
            pack_artifact_bundle(self.run, self.run / "bad.tar.gz")

    def test_untrusted_manifest_cannot_escape_bundle(self):
        finalize_artifact_manifest(self.run)
        manifest_path = self.run / "deliverables/artifact_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["files"].append({"path": "../outside", "size_bytes": 0, "sha256": "0" * 64})
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        report = verify_artifact_bundle(self.run)
        self.assertFalse(report["complete"])
        self.assertTrue(any("unsafe" in error for error in report["errors"]))

    def test_failed_runner_still_snapshots_audits_and_finalizes(self):
        sequence = []
        spec = SimpleNamespace(run_dir=self.run)

        def build(*args, **kwargs):
            sequence.append("summary")
            return {"complete": False, "observed_source_samples": 1}

        def audit(*args, **kwargs):
            sequence.append("audit")
            return {"complete": False, "errors": ["invalid planner"]}

        def finalize(*args, **kwargs):
            sequence.append("manifest")
            audit_file = self.run / "deliverables/trace_completeness_audit.json"
            self.assertEqual(json.loads(audit_file.read_text())["errors"], ["invalid planner"])
            self.assertEqual(
                json.loads((self.run / "launcher_config.json").read_text())["launcher_exit_code"],
                7,
            )
            return {"complete": True, "errors": []}

        with patch("run_qwen3_8b._snapshot_service_logs", side_effect=lambda _: sequence.append("snapshot")), \
             patch("run_qwen3_8b.build_deliverables", side_effect=build), \
             patch("run_qwen3_8b.audit_intent_trace_completeness", side_effect=audit), \
             patch("run_qwen3_8b.finalize_artifact_manifest", side_effect=finalize):
            code = _postflight_intent_run(spec, 2, None, "smoke", 7)
        self.assertEqual(code, 7)
        self.assertEqual(sequence, ["snapshot", "summary", "audit", "manifest"])


if __name__ == "__main__":
    unittest.main()
