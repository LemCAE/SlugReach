"""Evaluate frozen checkpoints without repeating offline dataset preparation."""

import torch

from . import course, models, study
from .core import ROOT, batch, learn, trials


def evaluate_all():
    for seed in study.SEEDS:
        for arm in ("timed", "gru", "local"):
            name = arm if seed == 11 else arm + str(seed)
            models.evaluate(name, "test")
            study.metrics(name, None)
    for name in ("single", "mixed", "weighted"):
        models.evaluate(name, "test", study.TIMING)
        study.metrics(name, study.TIMING)
    for name in ("size4", "size16", "size32", "long"):
        models.evaluate(name, "test")
    for skill in ("transfer", "wall", "detour"):
        models.evaluate("solo-" + skill, "test", [skill])
    for arm in ("goal", "d0", "d8", "d9", "log", "wide"):
        models.evaluate(arm, "test", study.FIELD)


def rl(seed=11):
    cases = [
        d["case"] for d in trials("test") if d["case"]["skill"] in ("gap", "transfer", "wall", "pounce")
    ]
    for arm in ("bc", "0", "9"):
        net, cp = learn.load("timed11")
        name = "ppo" + arm + "s" + str(seed)
        if arm != "bc":
            state = torch.load(ROOT / name / "latest.pt", weights_only=True)
            net.load_state_dict(state["model"])
            name += "-r" + str(len(state["curve"]))
        batch(name + "-test", cases, lambda c: learn.controller(net, "timed", c), course)


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        evaluate_all()
    else:
        rl(int(sys.argv[1]))
