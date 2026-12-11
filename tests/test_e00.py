import tempfile
import unittest
from pathlib import Path

try:
    import gymnasium
except ModuleNotFoundError as exc:
    if exc.name != "gymnasium":
        raise
    raise unittest.SkipTest("E00 dependencies are installed separately.") from exc

import numpy as np

from experiments.e00.environment import ACTIONS, Environment, GAMMA, NEUTRAL, potential
from experiments.e00.tasks import BUDGET, build
from experiments.e00b.cases import DiagnosticEnvironment, build as diagnostic_cases, opening_differences


TASK = dict(id="fixture", course="T01", room="LAB_FIXTURE", seed=1, spawn=(4, 4),
            target=(6.5, 4.58), floor=3, geometry={})


def state(tick, x, action=NEUTRAL, contact=True):
    return dict(tick=tick, game_clock=20+tick, room=TASK["room"], dead=False,
                facing=1, input=ACTIONS[action], requested=ACTIONS[action],
                body_mode="Default", animation="None", can_jump=0, can_wall_jump=0,
                want_to_jump=0, charge=0, jump_boost=0,
                chunks=[dict(position=dict(x=x*20, y=96), velocity=dict(x=0, y=0),
                             contact_x=0, contact_y=-int(contact)) for _ in range(2)])


class FakeBridge:
    last_reset_ms = 1
    pairs = ((6.5, True), (6.5, True))

    def load_room(self, _room):
        pass

    def reset(self, *, spawn, seed):
        self.tick = 0
        return state(0, 4.5, contact=False)

    def terrain(self):
        return dict(width=12, height=10, tiles=["B"*12 if y == 3 else "A"*12 for y in range(10)])

    def step(self, action, ticks):
        assert ticks == 2
        frames = [state(self.tick+i, x, ACTIONS.index(action), contact)
                  for i, (x, contact) in enumerate(self.pairs, 1)]
        self.tick += ticks
        return dict(state=frames[-1], frames=frames, actual_ticks=2, elapsed_ms=1,
                    termination="tick_limit")


class E00Contract(unittest.TestCase):
    def setUp(self):
        self.bridge = FakeBridge()
        self.env = Environment(self.bridge)
        self.initial, _ = self.env.reset(options={"task": TASK})

    def test_action_mapping_and_success(self):
        self.assertEqual(ACTIONS[NEUTRAL], dict(x=0,y=0,jump=False))
        self.assertEqual(len({tuple(a.values()) for a in ACTIONS}), 18)
        self.assertTrue(self.env.observation_space.contains(self.initial))
        self.assertEqual(self.initial["terrain"][0, 9, 10], 1)
        action = ACTIONS.index(dict(x=1, y=0, jump=True))
        obs, reward, term, trunc, info = self.env.step(action)
        self.assertEqual(int(np.argmax(obs["body"][-18:])), action)
        self.assertEqual((term, trunc, info["success_tick"], info["actual_ticks"]), (True,False,2,2))
        self.assertAlmostEqual(reward, 1-potential((4.5,4.8), TASK["target"]))
        with self.assertRaises(ValueError):
            self.env.step(action)

    def test_air_crossing_and_timeout_preserve_final_potential(self):
        self.bridge.pairs = ((6.5, False), (6.5, True))
        _, _, term, _, _ = self.env.step(NEUTRAL)
        self.assertFalse(term)
        self.bridge.pairs = ((5.5, False), (5.75, False))
        while self.env.state["tick"] < BUDGET["T01"]:
            before = self.env.phi
            _, reward, term, trunc, info = self.env.step(NEUTRAL)
        self.assertEqual((term, trunc, info["end"]), (False,True,"TIMEOUT"))
        self.assertAlmostEqual(reward, GAMMA*potential((5.75,4.8),TASK["target"])-before)
        self.env.reset(options={"task": TASK})
        self.assertEqual(self.env.stable, 0)
        self.assertEqual(self.env.state["tick"], 0)

    def test_success_crosses_batch_boundary(self):
        self.bridge.pairs = ((6.5, False), (6.5, True))
        self.env.step(NEUTRAL)
        self.bridge.pairs = ((6.5, True), (7.3, False))
        _, _, terminated, _, info = self.env.step(NEUTRAL)
        self.assertTrue(terminated)
        self.assertEqual((info["success_tick"], info["tick"]), (3, 4))

    def test_clock_mismatch_stops_episode(self):
        self.bridge.tick = 2
        with self.assertRaisesRegex(RuntimeError, "mismatch"):
            self.env.step(NEUTRAL)

    def test_seeded_room_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            split = build(directory, 3)
            self.assertEqual(split, build(directory, 3))
            groups = {key: {task["room"] for task in cases} for key, cases in split.items()}
            self.assertEqual(sum(map(len, groups.values())), len(set.union(*groups.values())))
            self.assertEqual(len(split["test"]), 144)

    def test_diagnostic_handoff_keeps_native_history_and_full_budget(self):
        self.bridge.pairs = ((4.6, True), (4.7, True))
        env = DiagnosticEnvironment(self.bridge)
        move = ACTIONS.index(dict(x=1, y=0, jump=False))
        obs, _ = env.reset(options={"task": TASK | dict(prefix=[NEUTRAL, move])})
        self.assertEqual([frame["tick"] for frame in env.prefix_frames], [1, 2, 3, 4])
        self.assertEqual(int(np.argmax(obs["body"][-18:])), move)
        for _ in range(BUDGET["T01"] // 2):
            _, _, terminated, truncated, info = env.step(NEUTRAL)
        self.assertEqual((terminated, truncated, info["tick"]), (False, True, 204))

    def test_mixed_diagnostic_room_has_gap_and_obstacle(self):
        with tempfile.TemporaryDirectory() as directory:
            cases = diagnostic_cases(directory)
            self.assertEqual(len(cases), 38)
            mixed = next(task for task in cases if task["group"] == "mixed")
            tiles = (Path(directory) / (mixed["room"] + ".txt")).read_text().splitlines()[11].split("|")
            solid, opening = mixed["geometry"]["features"]
            self.assertEqual(tiles[solid[1]*38 + 37 - 4], "1")
            self.assertEqual(tiles[opening[1]*38 + 37 - 3], "0")
            self.assertEqual(tiles[(opening[1]+opening[2])*38 + 37 - 3], "1")

    def test_diagnostic_opening_allows_only_a_constant_clock_origin_shift(self):
        prefix = [state(1, 4.5), state(2, 4.5)]
        reference = {"initial": prefix[-1], "prefix_frames": prefix}
        shifted = [frame | {"game_clock": frame["game_clock"]+1} for frame in prefix]
        self.assertEqual(opening_differences(shifted[-1], shifted, reference), ([], 1))
        shifted[0] = shifted[0] | {"game_clock": 21}
        self.assertEqual(opening_differences(shifted[-1], shifted, reference), (["prefix_frames"], 1))
        moved = state(2, 4.6)
        self.assertEqual(opening_differences(moved, prefix, reference), (["chunks"], 0))
