import tempfile
import unittest
from pathlib import Path

from tools.p02_trend import marks


class ResetDiagnostics(unittest.TestCase):
    def test_match_only_first_unload_after_each_marker(self):
        line = "Total: 12 ms (MarkObjects: 10.45 ms DeleteObjects: 0 ms)"
        self.assertEqual(marks([line, "SlugReach reset 2", line, line.replace("10.45", "11"),
                                "SlugReach reset 3", "SlugReach reset 4", line]), {2: 10.45, 4: 10.45})

    def test_cell_isolation_and_single_den(self):
        from tools.p02_arena import build
        with tempfile.TemporaryDirectory() as tmp:
            for count in (2, 4):
                path = Path(tmp) / (build(tmp, count) + ".txt")
                lines = path.read_text().splitlines()
                self.assertEqual(lines[1], f"{count*64}*38|-1|0")
                self.assertEqual(lines[3].split("|"), [f"{1280*i},0" for i in range(count)])
                self.assertTrue(path.with_name(f"{path.stem}_{count}.png").is_file())
                tiles = lines[11].split("|")[:-1]
                self.assertEqual(len(tiles), 64*38*count)
                self.assertEqual(tiles.count("4,3"), 1)
                for i in range(1, count):
                    seam = i*64*38
                    self.assertEqual(tiles[seam-38:seam+38], ["1"]*76)

    def test_local_keeps_velocity_and_source(self):
        from tools.p02_arena import local
        state = dict(room="LAB", game_clock=9, chunks=[dict(position=dict(x=1290, y=90),
                                                          velocity=dict(x=2, y=0))])
        sample = local(state, 4, 64)
        self.assertEqual(sample["game_clock"], 5)
        self.assertEqual(sample["chunks"][0]["position"], dict(x=10, y=90))
        self.assertEqual(sample["chunks"][0]["velocity"]["x"], 2)
        self.assertEqual(state["chunks"][0]["position"]["x"], 1290)
