"""Structural tests only. Native evidence lives in the independent trial logs."""
import tempfile
import unittest
from pathlib import Path

from experiments.phase2 import skills
from simulator.bridge import normalize_action


def fixture(x, y, animation="None"):
    chunk = dict(position=dict(x=20*x, y=20*y), velocity=dict(x=0, y=0), contact_y=-1)
    return dict(chunks=[chunk, chunk], body_mode="Stand", animation=animation,
                charge=0, can_jump=1, can_wall_jump=0, shortcut=False,
                dead=False, held=["", ""], has_water=False, gravity=1)


class Skills(unittest.TestCase):
    def test_valid_layouts(self):
        with tempfile.TemporaryDirectory() as tmp:
            tasks = skills.cases(Path(tmp), "valid")
            self.assertEqual([c["skill"] for c in tasks], list(skills.SKILLS))
            for c in tasks:
                with self.subTest(skill=c["skill"]):
                    lines = (Path(tmp)/(c["room"]+".txt")).read_text().splitlines()
                    cells = lines[11].strip("|").split("|")
                    self.assertEqual(len(cells), 64*38)
                    for x, y in (c["spawn"], c["goal"]):
                        self.assertEqual(cells[38*x+37-y].split(",")[0], "0")
                    s = fixture(*c["spawn"])
                    normalize_action(skills.teacher(c, s, []))
                    self.assertFalse(skills.success(c, s, []))
                    if c["skill"] == "pipe":
                        self.assertEqual(cells.count("4,3"), 3)  # two mouths plus den

    def test_evidence_required(self):
        for skill in ("combo", "transfer", "descend", "cross", "pipe", "pounce",
                      "throw", "wall", "slide", "beamgap", "surface", "shore"):
            with self.subTest(skill=skill):
                case = dict(skill=skill, edge=4, goal=[8, 11])
                s = fixture(8.5, 11.5, "ClimbOnBeam")
                self.assertFalse(skills.success(case, s, [(s, skills.action())]))

    def test_pipe_and_combo(self):
        case = dict(skill="pipe", edge=10, goal=[16, 7])
        end = fixture(16, 7, "ClimbOnBeam")
        start = fixture(9.5, 5)
        self.assertTrue(skills.success(case, end, [(dict(start, shortcut=True), skills.action())]))
        self.assertTrue(skills.success(dict(case, skill="combo"), end, [(start, skills.action(1, jump=True))]))
        self.assertFalse(skills.success(case, dict(end, shortcut=True), [(start, skills.action())]))

    def test_charge_release(self):
        case = dict(skill="pounce", edge=10, goal=[16, 4])
        s = dict(fixture(9, 4), body_mode="Crawl")
        history = [(s, skills.action())]*5
        self.assertTrue(skills.teacher(case, dict(s, charge=19), history)["jump"])
        self.assertFalse(skills.teacher(case, dict(s, charge=20), history)["jump"])
