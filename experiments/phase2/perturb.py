"""C2 random legal approach state and paired mechanism controls."""
import random

from . import skills
from .learn import controller, load
from .native import ROOMS, batch


def random_starts(seed=20261212):
    rng = random.Random(seed)
    cases = []
    for c in skills.cases(ROOMS, "clean"):
        if c["skill"] not in ("gap", "pole", "combo", "pipe", "ledge", "pounce"):
            continue
        for i in range(5):
            x, y = c["spawn"]
            dx = rng.choice((-2, -1, 0, 1))
            prefix = [[dict(x=rng.randint(-1, 1), y=rng.randint(-1, 1), jump=rng.random() < .4),
                       rng.randint(3, 10)]]
            cases.append(dict(c, spawn=[x+dx, y], prefix=prefix, seed=rng.randrange(2**24),
                              generator_seed=seed, draw=i))
    return cases


if __name__ == "__main__":
    tasks = random_starts()
    for name in ("expert", "local11", "dag11", "timed11"):
        if name == "expert":
            batch("c2-"+name, tasks, skills, lambda c: skills.teacher)
        else:
            model, meta = load(name)
            batch("c2-"+name, tasks, skills, lambda c: controller(model, meta["arm"], c))
