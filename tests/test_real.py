import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.phase2 import real
from simulator.bridge import normalize_action


class RealProbeTests(unittest.TestCase):
    def test_head_must_be_in_target_and_live_in_room(self):
        case = dict(room="LAB_TEST", goal=[3, 5])
        state = dict(room="LAB_TEST", dead=False, shortcut=False,
                     chunks=[dict(position=dict(x=60, y=119.9))])
        self.assertTrue(real.success(case, state, []))
        for change in (dict(dead=True), dict(shortcut=True), dict(room="OTHER"),
                       dict(chunks=[dict(position=dict(x=60, y=120))])):
            self.assertFalse(real.success(case, state | change, []))

    def test_private_output_only_and_test_isolation(self):
        with self.assertRaises(ValueError):
            real.cases(real.ROOT)
        with self.assertRaises(ValueError):
            real.cases(real.WORLD)
        with self.assertRaises(ValueError):
            real.cases(real.ROOT / "outputs", "train")
        with patch.object(real, "_read", return_value=(["NAME"], {"terrain_sha256": "same"})):
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                real.cases(real.ROOT / "outputs", "test")

    @unittest.skipUnless(real.WORLD.exists(), "Requires private Rain World copy")
    def test_uncut_imports_and_actions(self):
        with tempfile.TemporaryDirectory(dir=real.ROOT / "outputs") as directory:
            tasks = real.cases(directory) + real.cases(directory, "valid")
            self.assertEqual(len(tasks), 13)
            self.assertEqual(len({t["terrain_sha256"] for t in tasks}), 13)
            hashes = set()
            for t in tasks:
                lines, _ = real._read(t["source"], t["spawn"], t["goal"])
                room = Path(directory) / t["room"]
                self.assertEqual(room.with_suffix(".txt").read_text().splitlines()[1:], lines[1:])
                self.assertEqual(json.loads(room.with_suffix(".json").read_text())["gravity"], t["gravity"])
                hashes.add(real._native_hash(lines))
                x, y = t["spawn"]
                s = dict(chunks=[dict(position=dict(x=x*20+10, y=y*20+10))],
                         animation="None", shortcut=False, can_wall_jump=0, can_jump=1)
                normalize_action(real.teacher(t, s, []))
            self.assertEqual(len(hashes), 13)
