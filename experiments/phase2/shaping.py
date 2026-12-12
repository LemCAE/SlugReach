"""Prespecified RL screen and matched replications. One active client."""
import argparse
from . import rl, learn
from .native import ROOT
from .suite import SEEDS


def run(stage):
    if stage == "extend":
        for version in (None, 9):
            name = "long-"+("none" if version is None else "9")
            rl.train(name, "local11", version, rounds=8,
                     resume=(ROOT/"models"/(name+".pt")).is_file())
            learn.evaluate(name, "test", rl.COURSE)
        return
    # Size the first screen for sensitivity to shaping, not convergence.
    if stage == "screen":
        groups = [(11, "local", v, False) for v in (None, 0, 2, 7, 8, 9)]
        groups.extend([(11, "d9", None, False), (11, "d9", 9, False), (11, "local", None, True)])
    else:
        groups = [(s, "local", v, False) for s in SEEDS[1:] for v in (None, 9)]
    for seed, arm, v, scratch in groups:
        base = arm+str(seed)
        name = f"rl-{base}-" + ("none" if v is None else str(v)) + ("-scratch" if scratch else "")
        rl.train(name, base, v, resume=(ROOT/"models"/(name+".pt")).is_file(), scratch=scratch)
        learn.evaluate(name, "test", rl.COURSE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("screen", "repeat", "extend"))
    run(parser.parse_args().stage)
