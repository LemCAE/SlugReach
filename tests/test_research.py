import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from tools import research_assets as assets
from tools import research_runs as runs


class ResearchTests(unittest.TestCase):
    def setUp(self):
        scratch = self.enterContext(TemporaryDirectory())
        self.root = Path(scratch)
        self.enterContext(patch.object(runs, "RUNS", self.root / "runs"))
        self.enterContext(patch.object(runs.subprocess, "check_output", return_value="abc\n"))
        self.spec = dict(operation="fit", args=dict(epochs=4), runtime=None)
        self.identity = dict(code={"code": "a"}, inputs={"data": "a"}, environment={})
        self.fingerprint = self.enterContext(patch.object(runs, "identity", return_value=self.identity))

    def execute(self, spec, output, attempt):
        (output / "artifact").write_text("result")
        return dict(attempt=attempt)

    def test_reuse_requires_same_spec_identity_and_outputs(self):
        with patch.object(runs, "_execute", side_effect=self.execute) as work:
            self.assertFalse(runs.run("study", self.spec)["reused"])
            self.assertTrue(runs.run("study")["reused"])
            with self.assertRaisesRegex(ValueError, "Different run specification"):
                runs.run("study", dict(self.spec, args=dict(epochs=8)))
            self.fingerprint.return_value = dict(self.identity, inputs={"data": "b"})
            with self.assertRaisesRegex(ValueError, "identity changed"):
                runs.run("study")
            self.fingerprint.return_value = self.identity
            (runs.RUNS / "study/artifacts/artifact").write_text("tamper")
            with self.assertRaisesRegex(ValueError, "Existing run invalid"):
                runs.run("study")
            self.assertEqual(work.call_count, 1)

    def test_interrupted_or_failed_run_keeps_attempt_history(self):
        errors = [KeyboardInterrupt(), RuntimeError("failure")]
        for error in errors:
            name = type(error).__name__
            expected = "incomplete" if isinstance(error, KeyboardInterrupt) else "failed"
            with patch.object(runs, "_execute", side_effect=error):
                with self.assertRaises(KeyboardInterrupt if expected == "incomplete" else ValueError):
                    runs.run(name, self.spec)
            path = runs.RUNS / name / "run.json"
            self.assertEqual(runs.read_json(path)["state"], expected)
            with patch.object(runs, "_execute", side_effect=self.execute):
                self.assertEqual(runs.run(name)["result"]["attempt"], 2)
            self.assertEqual([a["state"] for a in runs.read_json(path)["attempts"]], [expected, "complete"])

    def test_input_drift_during_run_invalidates_receipt(self):
        self.fingerprint.side_effect = [self.identity, dict(self.identity, inputs={"data": "b"})]
        with patch.object(runs, "_execute", side_effect=self.execute):
            with self.assertRaisesRegex(ValueError, "Inputs changed during execution"):
                runs.run("drift", self.spec)
        self.assertEqual(runs.read_json(runs.RUNS / "drift/run.json")["state"], "invalid")

    def test_run_name_cannot_adopt_an_unidentified_artifact(self):
        orphan = runs.RUNS / "orphan/artifacts"
        orphan.mkdir(parents=True)
        (orphan / "file").write_text("earlier evidence")
        with self.assertRaisesRegex(ValueError, "without a receipt"):
            runs.run("orphan", self.spec)
        self.assertEqual((orphan / "file").read_text(), "earlier evidence")

    def test_historical_hash_scope_never_creates_catalogue(self):
        with patch.dict(assets.ARCHIVES, phase3=self.root):
            self.assertEqual(assets.history_verify("phase3")["state"], "unverified")
            trajectory = self.root / "group/trajectory"
            trajectory.parent.mkdir()
            trajectory.write_text("data")
            manifest = self.root / "catalogue.json"
            text = json.dumps(dict(git="abc", assets=assets.snapshot([trajectory], root=self.root)))
            manifest.write_text(text)
            self.assertEqual(assets.history_verify("phase3", "group")["state"], "complete")
            trajectory.write_text("edit")
            self.assertEqual(assets.history_verify("phase3", "group")["state"], "invalid")
            trajectory.unlink()
            self.assertEqual(assets.history_verify("phase3", "group")["state"], "incomplete")
            self.assertEqual(manifest.read_text(), text)

    def test_partial_ppo_rollout_is_archived_at_checkpoint_boundary(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires the project PyTorch environment")
        from experiments.phase3.ppo import recover_round

        for name in ("0000-000.json.gz", "0001-000.json.gz", "0001-001.json.part", "latest.tmp"):
            (self.root / name).write_text(name)
        curve = [dict(episodes=[{}])]
        recover_round(self.root, curve)
        archive, = self.root.glob("interrupted-*")
        self.assertEqual({p.name for p in archive.iterdir()},
                         {"0001-000.json.gz", "0001-001.json.part", "latest.tmp"})
        self.assertEqual((self.root / "0000-000.json.gz").read_text(), "0000-000.json.gz")
        (self.root / "0000-000.json.gz").unlink()
        with self.assertRaisesRegex(ValueError, "Missing committed rollouts"):
            recover_round(self.root, curve)

    def test_bc_resume_after_checkpoint_before_metadata(self):
        try:
            import torch
        except ImportError:
            self.skipTest("Requires the project PyTorch environment")
        from experiments.phase3 import models

        fixture = dict(case={}, environment="fixture", decisions=2)
        sequence = torch.tensor([[0.1, 0.2], [0.4, 0.3]]), torch.tensor([0, 1]), torch.ones(2)
        full = self.root / "full"
        resumed = self.root / "resumed"
        with (patch.object(models, "data", return_value=[fixture]),
              patch.object(models, "sequence", return_value=sequence),
              patch.object(models.native, "revision", return_value="abc")):
            models.fit("policy", "gru", epochs=5, model_dir=full)
            with patch.object(models, "write_metadata", side_effect=KeyboardInterrupt()):
                with self.assertRaises(KeyboardInterrupt):
                    models.fit("policy", "gru", epochs=5, model_dir=resumed)
            self.assertFalse((resumed / "policy.json").exists())
            models.fit("policy", "gru", epochs=5, model_dir=resumed)
        expected = torch.load(full / "policy.pt", weights_only=True)
        actual = torch.load(resumed / "policy.pt", weights_only=True)
        for key in ("model", "opt", "rng", "curve"):
            torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)
        self.assertEqual(len(runs.read_json(resumed / "policy.json")["curve"]), 5)
