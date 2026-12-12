"""Architecture-matched confirmation of the timing features."""
import argparse
from . import learn, chain
from .native import ROOT
from .suite import SEEDS


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("fit", "evaluate"))
    args = p.parse_args()
    for seed in SEEDS:
        for arm in ("timed", "padded"):
            name = arm+str(seed)
            if args.stage == "fit":
                if not (ROOT/"models"/(name+".pt")).exists():
                    learn.fit(name, arm, seed, "expert-train")
            else:
                chain.evaluate([name])
                for split in ("test", "stress"):
                    learn.evaluate(name, split, ["jump", "transfer", "wall", "pounce"], "-events")
