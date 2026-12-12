import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipUnless(torch, "Requires the project PyTorch environment")
class Phase3Tests(unittest.TestCase):
    def test_bootstrap(self):
        from experiments.phase3.ppo import returns
        self.assertEqual(returns([1],[.5],10,[0]),[.5])
        self.assertEqual(returns([0],[.5],1,[.9]),[.4])
        first,last = returns([0,1],[0,0],99,[.9,0])
        self.assertEqual(last,1)
        self.assertAlmostEqual(first,.855)

    def test_duration(self):
        from experiments.phase3.models import repeat
        s = dict(can_wall_jump=0,charge=0,animation="None")
        a = dict(jump=False,throw_item=False)
        self.assertEqual(repeat(s,a,[]),2)
        self.assertEqual(repeat(dict(s,charge=18),a,[]),1)
        self.assertEqual(repeat(s,a,[(s,dict(a,jump=True))]),1)

    def test_gru_reset(self):
        from experiments.phase3.models import Policy
        net = Policy(5,"gru")
        x = torch.randn(1,5,5)
        full,_ = net(x)
        left,h = net(x[:,:3])
        right,_ = net(x[:,3:],h)
        torch.testing.assert_close(full,torch.cat([left,right],1))
        torch.testing.assert_close(full,net(x)[0])

    def test_water_geometry(self):
        import numpy as np
        from experiments.phase3.water import route
        s = dict(water_level=300,chunks=[dict(position=dict(x=100,y=300))])
        grid = np.zeros((24,24))
        self.assertEqual(route(grid,s,[19,15]),[[19,15]])
        grid[12:20,9:13]=1
        goals = route(grid,s,[19,15])
        self.assertLess(goals[0][1],12)
        self.assertGreater(goals[1][0],12)

    def test_budget(self):
        from experiments.phase3.core import adapt
        with patch("experiments.phase3.core.calibration",return_value={"crawl":8}):
            c = dict(skill="crawl",limit=65,spawn=[4,4],goal=[13,4])
            self.assertGreater(adapt(c)["limit"],75)
            self.assertEqual(c["limit"],65)

    def test_split(self):
        from experiments.phase3 import course
        with TemporaryDirectory() as tmp,patch.object(course,"ROOMS",Path(tmp)):
            a = course.make("double","test",0)
            b = course.make("double","test",1)
            self.assertLess(a["spawn"][0],a["goal"][0])
            self.assertGreater(b["spawn"][0],b["goal"][0])
            self.assertEqual(course.make("double","test",0),a)
