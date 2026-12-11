import unittest

from tools.p01 import relative_clock, summary


class PerformanceChecks(unittest.TestCase):
    def test_percentiles_use_interpolation_and_keep_sample_count(self):
        result = summary([40, 10, 30, 20])
        self.assertAlmostEqual(result.pop("p99"), 39.7)
        self.assertEqual(result, dict(n=4, mean=25, p50=25, p95=38.5))
        self.assertEqual(summary([4]), dict(n=1, mean=4, p50=4, p95=4, p99=4))

    def test_clock_normalization_only_shifts_origin(self):
        state = {"game_clock": 18, "tick": 3, "chunks": [{"contact_y": -1}]}
        normalized = relative_clock(state, 15)
        self.assertEqual(normalized, state | {"game_clock": 3})
        self.assertEqual(state["game_clock"], 18)
        self.assertNotEqual(normalized, relative_clock(state, 16))
