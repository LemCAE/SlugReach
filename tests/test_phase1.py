import json
import tempfile
import unittest
from pathlib import Path

from environments.generators.room import KINDS, generate
from experiments.run import hit_target, store
from simulator.bridge import normalize_action


class Phase1Tests(unittest.TestCase):
    def test_generated_rooms_have_consistent_geometry_and_spawn(self):
        with tempfile.TemporaryDirectory() as temporary:
            for layout in KINDS:
                with self.subTest(layout=layout):
                    room = generate(temporary, "LAB_TEST", layout)
                    lines = room.read_text(encoding="ascii").splitlines()
                    self.assertEqual(len(lines), 12)
                    width, height = map(int, lines[1].split("|")[0].split("*"))
                    tiles = lines[11].split("|")[:-1]
                    self.assertEqual(len(tiles), width * height)
                    settings = json.loads(room.with_suffix(".json").read_text(encoding="utf-8"))
                    position = settings["spawn_x"] * height + height - 1 - settings["spawn_y"]
                    self.assertEqual(tiles[position].split(",")[0], "0")
                    self.assertEqual(tiles[position + 1], "1")
                    self.assertIn("1,5", tiles)
                    self.assertTrue(room.with_name("LAB_TEST_1.png").read_bytes().startswith(b"\x89PNG"))
                    self.assertEqual("0,1" in tiles, layout == "poles")

    def test_action_alias_and_validation(self):
        self.assertEqual(normalize_action({"x": -1, "throw": True}),
                         {"x": -1, "y": 0, "jump": False, "grab": False, "throw_item": True})
        for value in ({"x": True}, {"y": 2}, {"jump": 1}, {"bad": 0}):
            with self.assertRaises(ValueError):
                normalize_action(value)

    def test_dedup_and_target(self):
        with tempfile.TemporaryDirectory() as temporary:
            uid = store(temporary, {"width": 4, "height": 3})
            self.assertEqual(uid, store(temporary, {"height": 3, "width": 4}))
            self.assertEqual(len(list(Path(temporary).iterdir())), 1)
        state = {"room": "LAB", "thrown": "Spear",
                 "chunks": [{"position": {"x": 22, "y": 41}}]}
        self.assertTrue(hit_target({"tile": [1, 2], "event": "thrown"}, state))
        self.assertFalse(hit_target({"room": "ELSEWHERE"}, state))


if __name__ == "__main__":
    unittest.main()
