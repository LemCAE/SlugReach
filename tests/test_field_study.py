import importlib.util
import unittest

if not all(importlib.util.find_spec(name) for name in ("numpy", "scipy")):
    raise unittest.SkipTest("requires experiments/potential_field/requirements.txt")

import numpy as np

from experiments.phase2.field_study import trajectory_metrics, trajectory_samples


def frame(tick, x, shortcut=False):
    return dict(tick=tick, chunks=[dict(position=dict(x=x, y=10))], shortcut=shortcut)


class TrajectoryStudyTests(unittest.TestCase):
    def test_sampling_uses_controlled_frames_through_first_hit(self):
        trace = dict(success_tick=6, steps=[
            dict(decision=-1, frames=[frame(1, 10)]),
            dict(decision=0, frames=[frame(2, 10), frame(3, 20, shortcut=True)]),
            dict(decision=1, frames=[frame(4, -1), frame(5, 20)]),
            dict(decision=2, frames=[frame(6, 10), frame(7, 20)]),
        ])
        free = np.array([[True, True]])
        samples, omitted = trajectory_samples(trace, free)
        self.assertEqual(samples, [(2, 0, 0), (5, 1, 0), (6, 0, 0)])
        self.assertEqual(omitted, dict(shortcut=1, masked=1))
        metrics = trajectory_metrics(np.array([[.4, .6]]), samples)
        self.assertEqual((metrics["rising"], metrics["falling"], metrics["unchanged"]), (0, 1, 0))
        self.assertEqual(metrics["start"], metrics["finish"])

    def test_flat_or_single_sample_has_no_correlation(self):
        p = np.array([[.4]])
        sample = (2, 0, 0)
        self.assertIsNone(trajectory_metrics(p, [sample])["rho"])
        flat = trajectory_metrics(p, [sample, (3, 0, 0)])
        self.assertIsNone(flat["rho"])
        self.assertEqual(flat["unchanged"], 1)
