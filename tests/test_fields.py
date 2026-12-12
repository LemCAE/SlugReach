import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

if not all(importlib.util.find_spec(m) for m in ("numpy", "scipy")):
    raise unittest.SkipTest("requires experiments/potential_field/requirements.txt")

import numpy as np

from experiments.phase2.fields import directed_field, field, grid
from experiments.potential_field.synthetic import room


class ArenaFields(unittest.TestCase):
    def test_arena_coordinates_and_pipe_exclusion(self):
        r = room("shortcut-terrain")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "LAB_FIELDS.txt"
            path.with_suffix(".json").write_text(json.dumps({"gravity": .5}))

            def write():
                data = "|".join(",".join(map(str, r.palette[i])) for i in r.indices[::-1].T.flat)
                path.write_text("LAB_FIELDS\n64*33|-1|0" + "\n"*10 + data + "|\n")
                return grid(path)

            g = write()
            for actual, expected in zip(g[:3], r.geometry()):
                np.testing.assert_array_equal(actual, expected)
            self.assertEqual(g[3], [((52, 13), (52, 19))])
            self.assertEqual(g[4], .5)
            for version in range(10):
                p = field(g, r.target, version)
                self.assertEqual(p[r.target[::-1]], 1)
                self.assertTrue(np.all((0 <= p) & (p <= 1)))
                self.assertTrue(np.all(p[g[0] == 1] == 0))
            r.indices[15, 51] = 5  # branch
            self.assertEqual(write()[3], [])
            r.indices[15, 51] = 1
            r.palette.append([1, 4])  # external exit
            r.indices[15, 52] = len(r.palette) - 1
            self.assertEqual(write()[3], [])

    def test_one_way_and_cost_of_approach(self):
        r = room("shortcut-sealed")
        g = (*r.geometry(), [], 1.)
        a, b = r.shortcuts[0]["endpoints"]
        baseline = field(g, r.target, 9)
        np.testing.assert_array_equal(directed_field(g, r.target, [(b, a)]), baseline)
        p = directed_field(g, r.target, [(a, b)])
        self.assertGreater(p[12, 52], 0)
        self.assertLess(p[12, 52], p[13, 52])
        self.assertEqual(p[13, 52], p[19, 52])
        reverse = directed_field(g, a, [(a, b)])
        self.assertEqual(reverse[19, 52], 0.)
        with self.assertRaises(ValueError):
            directed_field(g, a, [((52, 12), b)])

    def test_acyclic_chain_loop_and_dead_end(self):
        k = np.array([[4, 1, 4, 1, 4, 1, 4]])
        g = (k, k == 0, k == 0, [], 1.)
        a, b, c, d = [(i, 0) for i in range(0, 8, 2)]
        arcs = [(a, b), (b, c), (c, a), (a, b), (c, d), (d, d)]
        np.testing.assert_array_equal(directed_field(g, c, arcs), [[1, 0, 1, 0, 1, 0, 0]])
        np.testing.assert_array_equal(directed_field(g, d, arcs), [[1, 0, 1, 0, 1, 0, 1]])
        np.testing.assert_array_equal(directed_field(g, d, arcs[:3]), [[0, 0, 0, 0, 0, 0, 1]])
