import importlib.util
import unittest

if not all(importlib.util.find_spec(m) for m in ("torch", "gymnasium", "scipy")):
    raise unittest.SkipTest("Needs Phase 2 dependencies")

from experiments.phase2 import learn, rl
from experiments.e00.environment import ACTIONS
from simulator.bridge import normalize_action


class PhaseTwo(unittest.TestCase):
    def test_legacy_prefix_and_all_buttons(self):
        self.assertEqual(learn.KEYS[:18], [normalize_action(a) for a in ACTIONS])
        self.assertEqual(72, len({tuple(a.values()) for a in learn.KEYS}))

    def test_terminal_and_truncation(self):
        self.assertEqual(rl.shape(.2, .8, True), -.2*rl.ALPHA)
        self.assertAlmostEqual(rl.shape(.2, .8, False), rl.ALPHA*(rl.GAMMA*.8-.2))
        # A teleport and a temporary setback telescope, with no cross-reset bonus.
        p = [.3, .1, .9, .45]
        for terminal in (False, True):
            total = sum(rl.GAMMA**i * rl.shape(a, b, terminal and i == 2)
                        for i, (a, b) in enumerate(zip(p, p[1:])))
            expected = -p[0] if terminal else rl.GAMMA**3*p[-1]-p[0]
            self.assertAlmostEqual(total, rl.ALPHA*expected)

