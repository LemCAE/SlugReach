"""Fixed procedural splits. Mirror swimming courses, retain native skill predicates."""

import random
import sys

from .core import ROOMS, adapt, batch, real, skills
from .water import Swim

CORE = "jump pounce gap transfer wall pipe crawl beam flip slide roll throw shore combo low swim dive".split()
WATER = ("detour", "channel", "double")
SIZES = dict(train=32, valid=2, test=4, extra=12)


def make(skill, split, i):
    seed = 100000 * (1 + list(SIZES).index(split)) + 1000 * (CORE + list(WATER)).index(skill) + i
    r = random.Random(seed)
    edge = r.randint(*dict(train=(15, 26), valid=(27, 29), test=(30, 37), extra=(15, 26))[split])
    args = [edge, r.randint(4, 9), r.randint(2, 5)]
    name = f"LAB_P3_{skill.upper()}_{seed}"
    height = r.randint(13, 20)
    gravity = r.choice([0.35, 0.45, 0.55]) if skill == "low" else 1.0
    c = skills._build(
        ROOMS,
        "swim" if skill in WATER else skill,
        r.randrange(6),
        geometry=args,
        name=name,
        gravity=gravity,
        pole_height=height,
    )
    c.update(
        skill=skill, split=split, seed=seed, params=[args, height, gravity], teacher="p3.1", ordinal=i
    )
    if skill in WATER:
        path = (ROOMS / name).with_suffix(".txt")
        lines = path.read_text().splitlines()
        tiles = lines[11].split("|")
        level = r.randint(13, 19)
        lines[1] = f"64*38|{level}|0"
        bottom = level - r.randint(1, 5)
        width = args[2]
        right = edge + width + (5 if skill == "double" else 0)
        for x in range(edge, right):
            if skill == "double" and edge + 2 <= x < edge + 5:
                continue
            for y in range(bottom, level + 6):
                tiles[x * 38 + 37 - y] = "1"
        lines[11] = "|".join(tiles)
        path.write_text("\n".join(lines) + "\n")
        a, b = edge - r.randint(4, 7), right + r.randint(3, 6)
        if i % 2:
            a, b = b, a
        c.update(
            spawn=[a, level],
            goal=[b, bottom - 2 if skill == "channel" else level + 1],
            level=level,
            bottom=bottom,
            limit=120,
        )
    else:
        c = adapt(c)
    if i % 3 == 1 or split == "extra":
        c["prefix"] = [[dict(x=r.choice([-1, 1]), y=r.choice([-1, 0, 1])), r.randint(2, 9)]]
    return c


def success(c, s, h):
    if c["skill"] in WATER:
        return real.success(c, s, h) and s["body_mode"] == "Swimming"
    return skills.success(c, s, h)


def teacher(c):
    return Swim(c) if c["skill"] in WATER else skills.teacher


def collect(split):
    tasks = []
    for i in range(SIZES[split]):
        for skill in CORE + list(WATER):
            if split in ("train", "extra") and skill == "double":
                continue
            if (
                split == "train"
                and i >= 16
                and skill in ("crawl", "beam", "low", "swim", "dive", "jump")
            ):
                continue
            tasks.append(make(skill, split, i))
    if split == "train":
        for i in range(32, 64):
            tasks.extend(make(k, split, i) for k in ("pounce", "wall", "transfer", "detour"))
    batch(split, tasks, teacher, sys.modules[__name__])


if __name__ == "__main__":
    for split in sys.argv[1:] or ("train", "valid", "test"):
        collect(split)
