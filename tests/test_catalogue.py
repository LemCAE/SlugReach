import gzip
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.phase2 import catalogue


def _write_gz(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(payload, stream)


class CatalogueTests(unittest.TestCase):
    def test_source_digests_are_posix_and_include_potential_field(self):
        digests = catalogue.source_digests()
        self.assertIn("experiments/potential_field/model.py", digests)
        self.assertIn("experiments/potential_field/web/app.js", digests)
        self.assertIn("experiments/phase2/requirements-cpu.txt", digests)
        self.assertIn("simulator/bridge/__init__.py", digests)
        self.assertTrue(all("\\" not in key and "__pycache__" not in key for key in digests))

    def test_catalogue_build_and_verify_detect_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "outputs" / "phase2"
            code_root = base / "repo"
            (code_root / "experiments" / "phase2").mkdir(parents=True)
            (code_root / "experiments" / "phase2" / "sample.py").write_text("x = 1\n", encoding="utf-8")
            mod = base / "SlugReach.dll"
            mod.write_bytes(b"dll-bytes")

            _write_gz(root / "expert-train" / "000-walk.json.gz", {"terrain": "train-0"})
            (root / "expert-train" / "index.jsonl").write_text(
                json.dumps({"success": True, "decisions": 10, "frames": 20, "seconds": 0.5, "commit": "abc"}) + "\n",
                encoding="utf-8",
            )
            _write_gz(root / "c6valid" / "000-flat.json.gz", {"terrain": "valid-0"})
            for i in range(12):
                _write_gz(root / "c6" / f"{i:03}-probe.json.gz", {"terrain": f"test-{i}"})

            models_dir = root / "models"
            models_dir.mkdir(parents=True)
            (models_dir / "demo.pt").write_bytes(b"weights")
            (models_dir / "demo.json").write_text(
                json.dumps({"seed": 11, "schema": "dual-7x7-history-v1", "arm": "local",
                            "decisions": 100, "frames": 200, "seconds": 1.5, "commit": "abc"}),
                encoding="utf-8",
            )

            with patch.object(catalogue, "revision", return_value="deadbeef"):
                manifest = catalogue.catalogue(root=root, mod=mod, code_root=code_root)
                manifest_path = root / "catalogue.json"
                manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                summary = catalogue.verify(manifest_path, root=root, code_root=code_root)
                self.assertEqual(summary["models"], 1)
                self.assertEqual(summary["sources"], 1)

                (models_dir / "demo.pt").write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError, "corrupt asset"):
                    catalogue.verify(manifest_path, root=root, code_root=code_root)

    def test_sluggps_maps_env_override(self):
        with patch.dict(os.environ, {"SLUGGPS_MAPS": "D:/custom/maps.zip"}):
            import importlib
            from experiments.potential_field import maps
            reloaded = importlib.reload(maps)
            self.assertEqual(reloaded.DEFAULT_MAPS, Path("D:/custom/maps.zip"))
        import importlib
        from experiments.potential_field import maps
        importlib.reload(maps)
