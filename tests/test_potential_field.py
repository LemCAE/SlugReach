import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

if not all(importlib.util.find_spec(name) for name in ("numpy", "scipy")):
    raise unittest.SkipTest("requires experiments/potential_field/requirements.txt")

import numpy as np

from experiments.potential_field.maps import DEFAULT_MAPS, SlugGPS, classify_shortcuts
from experiments.potential_field.compare import observe
from experiments.potential_field.model import Options, Parameters, PRESETS, generate, shift
from experiments.potential_field.synthetic import CASES, room


class PotentialTests(unittest.TestCase):
    def test_wall_and_gap(self):
        grid = np.zeros((17, 23), dtype=int)
        grid[:, 11] = 1
        beam = grid < 0
        for mode in ("D2", "D3", "D8"):
            with self.subTest(mode=mode):
                closed = generate(grid, beam, beam, (15, 7), 1., Options(mode)).potential
                self.assertEqual(closed[7, 10], 0)
                self.assertTrue(np.isnan(closed[7, 11]))
                grid[15, 11] = 0
                opened = generate(grid, beam, beam, (15, 7), 1., Options(mode)).potential
                self.assertGreater(opened[7, 10], 0)
                self.assertGreater(opened[15, 10], opened[7, 10])
                grid[15, 11] = 1
        naive = generate(grid, beam, beam, (15, 7), 1., Options("D0"))
        self.assertGreater(naive.potential[7, 10], 0)

    def test_u_wrap(self):
        case = room("u")
        for mode in ("D2", "D3", "D8"):
            values = generate(*case.geometry(), case.target, case.gravity, Options(mode)).potential
            self.assertGreater(values[23, 20], values[7, 19])
            self.assertGreater(values[7, 19], 0)

    def test_gravity_toward_target(self):
        grid = np.zeros((29, 29), dtype=int)
        beam = grid > 0
        ratios = []
        for gravity in (0., .25, 1.):
            result = generate(grid, beam, beam, (14, 14), gravity, Options("D4"))
            ratios.append(result.potential[20, 14] / result.potential[8, 14])
            ratio_k = result.coefficients["down"][14, 14] / result.coefficients["up"][14, 14]
            self.assertAlmostEqual(ratio_k, np.exp(2 * .35 * gravity))
        self.assertAlmostEqual(ratios[0], 1.)
        self.assertLess(1., ratios[1])
        self.assertLess(ratios[1], ratios[2])

    def test_platform_reduces_loss_and_preserves_wall(self):
        case = room("hanging")
        k, v, h = case.geometry()
        local = generate(k, v, h, case.target, 1., Options("D7"))
        kernel = generate(k, v, h, case.target, 1., Options("D8"))
        self.assertEqual(kernel.platform[19, 32], 1.)
        self.assertEqual(kernel.platform[17, 32], 0.)
        self.assertEqual(kernel.vertical_beam[17, 32], 1.)
        self.assertEqual(kernel.vertical_beam[19, 32], 0.)
        self.assertEqual(kernel.coefficients["up"][17, 32], 0.)
        self.assertGreater(kernel.vertical_beam[16, 36], local.vertical_beam[16, 36])
        self.assertLess(kernel.decay[16, 36], local.decay[16, 36])
        self.assertGreater(kernel.coefficients["right"][19, 32], local.coefficients["right"][17, 32])
        self.assertGreater(kernel.platform[20, 36], 0.)

    def test_horizontal_beam_and_overlap(self):
        kind = np.zeros((25, 50), dtype=int)
        vertical = np.zeros_like(kind, dtype=bool)
        horizontal = vertical.copy()
        vertical[8:17, [15, 25]] = True
        horizontal[18, 32:40] = True
        result = generate(kind, vertical, horizontal, (37, 15), 0.)
        self.assertGreater(result.vertical_beam[12, 20], 0.)
        self.assertGreater(result.coefficients["right"][18, 35], result.coefficients["up"][18, 35])

    def test_disconnected_terrain_is_not_source(self):
        grid = np.zeros((15, 23), dtype=int)
        grid[:, 11] = 1
        beam = grid < 0
        beam[4:10, 4] = True
        result = generate(grid, beam, beam & False, (15, 7), 1.)
        self.assertEqual(result.vertical_beam[5, 4], 1)
        self.assertEqual(result.potential[5, 4], 0)
        self.assertEqual(result.vertical_beam[5, 12], 0)

    def test_maximum_principle_and_presets(self):
        for key in CASES:
            r = room(key)
            for preset in PRESETS:
                with self.subTest(room=key, preset=preset):
                    result = generate(*r.geometry(), r.target, r.gravity, Options(preset))
                    values = result.potential
                    x, y = r.target
                    self.assertEqual(values[y, x], 1.)
                    self.assertEqual(np.nanmax(values), 1.)
                    self.assertGreaterEqual(np.nanmin(values), 0.)
                    if preset < "D3":
                        continue
                    self.assertTrue(result.diagnostics["converged"])
                    finite = np.nan_to_num(values)
                    adjacent = np.maximum.reduce([shift(finite, dx, dy) for dx, dy in
                                                  ((-1, 0), (1, 0), (0, -1), (0, 1))])
                    mask = (finite > 0) & (finite >= adjacent)
                    mask[y, x] = False
                    self.assertFalse(mask.any())

    def test_ablations_and_smooth_parameter_change(self):
        r = room("three-high")
        args = (*r.geometry(), r.target, r.gravity)
        local = generate(*args, Options("D7"))
        override = generate(*args, Options("D8", kernel=False))
        np.testing.assert_array_equal(local.potential, override.potential)
        narrow = generate(*args, parameters=Parameters(beam_width=5))
        wider = generate(*args, parameters=Parameters(beam_width=5.01))
        self.assertGreater(wider.vertical_beam[16, 37], narrow.vertical_beam[16, 37])
        self.assertLess(np.nanmax(abs(wider.potential - narrow.potential)), .001)
        with self.assertRaises(ValueError):
            generate(*r.geometry(), (3, 0), r.gravity)
        with self.assertRaises(ValueError):
            Parameters(decay=0)


class ShortcutTests(unittest.TestCase):
    def solve(self, case, options=Options("D9")):
        r = room(case)
        return r, generate(*r.geometry(), r.target, r.gravity, options,
                           shortcuts=(link["endpoints"] for link in r.shortcuts))

    def test_without_shortcuts_and_disabled(self):
        for case, option in (("flat", Options("D9")), ("shortcut-detour", Options("D9", shortcut=False))):
            _, baseline = self.solve(case, Options("D8"))
            _, compared = self.solve(case, option)
            np.testing.assert_array_equal(baseline.potential, compared.potential)
            np.testing.assert_array_equal(baseline.decay, compared.decay)
            self.assertFalse(compared.coupled_shortcuts)

    def test_sealed_wall_and_target_boundary(self):
        _, baseline = self.solve("shortcut-sealed", Options("D8"))
        _, merged = self.solve("shortcut-sealed")
        self.assertEqual(baseline.potential[13, 52], 0.)
        self.assertEqual(merged.potential[13, 52], merged.potential[19, 52])
        self.assertGreater(merged.potential[12, 52], merged.potential[12, 51])
        self.assertTrue(np.isnan(merged.potential[15, 52]))
        self.assertEqual(merged.coefficients["up"][13, 52], 0.)
        _, target = self.solve("shortcut-target")
        self.assertEqual(target.potential[13, 52], 1.)
        self.assertEqual(target.potential[19, 52], 1.)
        _, with_d3 = self.solve("shortcut-sealed", Options("D3", shortcut=True))
        self.assertGreater(with_d3.potential[13, 52], 0.)

    def test_detour_and_combined_terrain(self):
        for case in ("shortcut-detour", "shortcut-terrain"):
            _, baseline = self.solve(case, Options("D8"))
            r, merged = self.solve(case)
            self.assertGreater(baseline.potential[12, 52], 0.)
            self.assertGreater(merged.potential[12, 52], baseline.potential[12, 52])
            for part in ("platform", "vertical_beam", "horizontal_beam", "decay"):
                np.testing.assert_array_equal(getattr(baseline, part), getattr(merged, part))
            for direction in baseline.coefficients:
                np.testing.assert_array_equal(baseline.coefficients[direction], merged.coefficients[direction])
            self.assertEqual(observe(r, merged, "D9")["positive_non_target_maxima"], 0)

    def test_multiple_pipes_loop_and_isolated_component(self):
        r, loop = self.solve("shortcut-loop")
        self.assertEqual(len(loop.coupled_shortcuts), 3)
        self.assertTrue(loop.diagnostics["converged"])
        self.assertEqual(observe(r, loop, "D9")["positive_non_target_maxima"], 0)
        for link in r.shortcuts:
            (ax, ay), (bx, by) = link["endpoints"]
            self.assertEqual(loop.potential[ay, ax], loop.potential[by, bx])
            self.assertGreater(loop.potential[ay, ax], 0.)
        _, isolated = self.solve("shortcut-isolated")
        self.assertEqual(isolated.potential[13, 52], 0.)
        self.assertEqual(isolated.potential[19, 52], 0.)

    def test_grouped_equations_with_self_edges_parallel_edges_and_cycle(self):
        kind = np.zeros((2, 2), dtype=int)
        beam = kind.astype(bool)
        # Both remaining members contribute an external edge into a different node.
        a, b, c, target = (1, 0), (1, 1), (0, 1), (0, 0)
        args = (kind, beam, beam, target, 0., Options("D3", shortcut=True))
        result = generate(*args, shortcuts=[(a, b), (b, a), (a, a)])
        expected = (1 + 1 / 2.07) / (2.14 - 1 / 2.07)
        self.assertAlmostEqual(result.potential[0, 1], expected)
        self.assertEqual(result.potential[0, 1], result.potential[1, 1])
        # Three mouths become one node. Internal edges cancel; two edges hit the target.
        result = generate(*args, shortcuts=[(a, b), (b, c), (c, a)])
        self.assertAlmostEqual(result.potential[0, 1], 2 / 2.21)
        self.assertEqual(result.potential[0, 1], result.potential[1, 0])
        self.assertEqual(result.diagnostics["connected_nodes"], 2)
        result = generate(*args, shortcuts=[(a, b), (b, c), (c, target), (target, a)])
        np.testing.assert_array_equal(result.potential, np.ones((2, 2)))

    def test_adapter_exclusions(self):
        r = room("shortcut-sealed")
        a, b = r.shortcuts[0]["endpoints"]
        path = r.shortcuts[0]["path"]
        raw = [{"kind": "normal", "start": a, "end": b, "path": path},
               {"kind": "normal", "start": b, "end": a, "path": path[::-1]}]
        for kind in ("exit", "den", "transport", "npc", "dead"):
            with self.subTest(kind=kind):
                links, status = classify_shortcuts(r.indices, r.palette, [dict(raw[0], kind=kind), raw[1]], ())
                self.assertFalse(links)
                self.assertEqual(status[a], "excluded_kind")
                self.assertEqual(status[b], "unconfirmed_direction")
        self.assertFalse(classify_shortcuts(r.indices, r.palette, raw[:1], ())[0])
        self.assertFalse(classify_shortcuts(r.indices, r.palette, raw, (a,))[0])
        grid = r.indices.copy()
        grid[15, 51] = 5  # A branch touching the path is ambiguous even if both traces agree.
        self.assertEqual(classify_shortcuts(grid, r.palette, raw, ())[1][a], "ambiguous_path")
        grid[15, 51] = 1
        grid[13, 51] = 0  # More than one direction opens out of this mouth.
        self.assertEqual(classify_shortcuts(grid, r.palette, raw, ())[1][a], "ambiguous_opening")


def _has_snapshot(path: Path) -> bool:
    try:
        if not path.is_file():
            return False
        with path.open("rb"):
            return True
    except OSError:
        return False


@unittest.skipUnless(_has_snapshot(DEFAULT_MAPS), "SlugGPS snapshot is not available")
class SlugGPSTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.maps = SlugGPS(DEFAULT_MAPS)

    def test_real_tiles_exits_and_versions(self):
        self.assertGreater(len(self.maps.catalogue()), 19_000)
        room = self.maps.room("white/SU/SU_A20")
        data, _ = self.maps.terrain(room.provenance["terrain_sha256"])
        x, y = 3, 2
        self.assertEqual(room.indices.shape, (35, 54))
        self.assertEqual(room.indices[y, x], data["cells"][x*35 + 34 - y])
        self.assertEqual(room.portals[1]["kind"], "exit")
        self.assertTrue(room.portals[1]["target"].startswith("white/SU/"))
        white = self.maps.room("white/CC/CC_B10")
        artificer = self.maps.room("downpour-artificer/CC/CC_B10")
        self.assertNotEqual(white.indices.shape, artificer.indices.shape)
        self.assertNotEqual(white.provenance["settings"], artificer.provenance["settings"])
        art = self.maps.room("downpour-artificer/DM/DM_AI")
        self.assertTrue(any("ZeroG" in line for line in art.provenance["gravity_hints"]))
        self.assertIn("未知", art.gravity_source)

    def test_already_unpacked(self):
        key = "white/SU/SU_A20"
        terrain = self.maps.rooms[key]["terrain"]
        with TemporaryDirectory() as temp, ZipFile(DEFAULT_MAPS) as archive:
            archive.extract("dataset.json.gz", temp)
            archive.extract(f"terrain/{terrain}.json.gz", temp)
            unpacked = SlugGPS(Path(temp)).room(key)
        np.testing.assert_array_equal(unpacked.indices, self.maps.room(key).indices)

    def test_real_internal_shortcut_pairing(self):
        room = self.maps.room("white/HI/HI_A23")
        self.assertEqual(len(room.shortcuts), 1)
        link = room.shortcuts[0]
        self.assertEqual(dict(zip(link["endpoints"], link["openings"])),
                         {(49, 15): (48, 15), (49, 21): (48, 21)})
        for p in room.portals:
            if p["kind"] != "normal":
                self.assertEqual(p["topology_status"], "excluded_kind")
        result = generate(*room.geometry(), room.target, room.gravity, Options("D9"),
                          shortcuts=[link["endpoints"]])
        self.assertEqual(result.potential[15, 49], result.potential[21, 49])
