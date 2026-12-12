"""Predeclared matched evaluations. Keep the native game exclusive."""
import argparse
from . import learn, skills
from .native import ROOT, ROOMS, batch

SEEDS = (11, 23, 47)
# Same probe list for all observation arms. Non-pipe D8 and D9 fields coincide.
PROBES = "gap ledge transfer wall pipe combo beamgap bend pole pounce jump slide".split()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["teacher", "screen", "aggregate", "compare", "full"])
    a = p.parse_args()
    if a.stage == "teacher":
        for split in ("valid", "test", "clean", "stress"):
            batch("expert-"+split, skills.cases(ROOMS, split), skills, lambda c: skills.teacher)
    if a.stage == "screen":
        for arm in ("goal", "d0", "d9", "d8"):
            learn.fit(arm+"11", arm, 11, "expert-train")
            learn.evaluate(arm+"11", "valid")
    if a.stage == "aggregate":
        learn.evaluate("local11", "train")
        learn.fit("dag11", "local", 11, "expert-train", aggregate="local11-train")
        learn.evaluate("dag11", "valid")
        for skill in ("gap", "pipe", "combo"):
            learn.fit("solo-"+skill, "local", 11, "expert-train", only=skill, epochs=128)
            for split in ("valid", "test", "stress"):
                learn.evaluate("solo-"+skill, split, [skill])
    if a.stage == "compare":
        for seed in SEEDS:
            for arm in ("local", "goal", "d0", "d9", "d8"):
                name = arm+str(seed)
                if not (ROOT/"models"/(name+".pt")).exists():
                    learn.fit(name, arm, seed, "expert-train")
                for split in ("test", "stress"):
                    learn.evaluate(name, split, PROBES, "-paired")
    if a.stage == "full":
        for name in ("local11", "dag11", "d911"):
            for split in ("test", "clean", "stress"):
                learn.evaluate(name, split)


if __name__ == "__main__":
    main()

