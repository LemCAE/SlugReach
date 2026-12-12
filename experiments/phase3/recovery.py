"""Closed-loop recovery from a shared legal off-policy prefix in held-out rooms."""

from . import course, models
from .core import batch, trials


def perturb():
    # One fixed clean case per skill. Force an initial retreat for 8 frames,
    # then grant the original, unchanged physical control budget.
    cases = []
    for d in trials("test"):
        c = d["case"]
        if c["ordinal"] == 0:
            direction = -1 if c["goal"][0] >= c["spawn"][0] else 1
            cases.append(dict(c, prefix=[[dict(x=direction, y=-1), 8]], split="perturb"))
    return cases


def main():
    tasks = perturb()
    batch("perturb-teacher", tasks, course.teacher, course)
    for name in ("size4", "size16", "size32", "timed", "aggregate", "long"):
        net, cfg = models.load(name)
        batch("perturb-" + name, tasks, lambda c: models.Control(c, net, cfg), course)


if __name__ == "__main__":
    main()
