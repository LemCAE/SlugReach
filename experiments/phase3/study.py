"""Reproducible screens, paired validation and held-out measurements."""

import json
import sys
from collections import Counter
from itertools import groupby

import numpy as np
import torch

from . import course, models
from .core import ROOT, batch, learn, real, trials
from .models import TIMING, Control, evaluate, fit, load, sequence
from .water import Swim

SEEDS = (11, 23, 47)
FIELD = ("gap", "pipe", "combo", "detour", "channel", "double")


def errors(seq, net):
    x, y, _ = seq
    with torch.no_grad():
        pred = net(x[None])[0][0].argmax(-1)
    row = dict(total=len(y), wrong=int((pred != y).sum()))
    for key in ("jump", "grab", "throw_item"):
        a, b = [np.array([int(learn.KEYS[j][key]) for j in ids]) for ids in (y, pred)]
        for label, sign in (("on", 1), ("off", -1)):
            t, u = [np.diff(v, prepend=0) == sign for v in (a, b)]
            row[key + label] = int(t.sum())
            row[key + label + "Miss"] = int((t & ~u).sum())
            row[key + label + "False"] = int((u & ~t).sum())
            near = np.flatnonzero(t)
            mask = sorted({j for i in near for j in range(max(0, i - 1), min(len(a), i + 2))})
            row["near"] = row.get("near", 0) + len(mask)
            row["nearWrong"] = row.get("nearWrong", 0) + int((pred[mask] != y[mask]).sum())

        def holds(v):
            return [len(list(g)) for k, g in groupby(v) if k]

        aa, bb = holds(a), holds(b)
        row[key + "HoldCount"] = max(len(aa), len(bb))
        row[key + "HoldError"] = sum(abs(i - j) for i, j in zip(aa + [0] * len(bb), bb + [0] * len(aa)))
    return row


def metrics(name, subset):
    net, cfg = load(name)
    rows = []
    for d in trials("test"):
        c = d["case"]
        if d["success"] and (not subset or c["skill"] in subset):
            row = errors(sequence(d, cfg["arm"], cfg["k"]), net)
            rows.append(dict(**row, room=c["room"], skill=c["skill"]))
    (ROOT / "models" / (name + "-edges.json")).write_text(json.dumps(rows))


def confirm():
    for seed in SEEDS:
        for arm in ("timed", "gru", "local"):
            name = arm if seed == 11 else arm + str(seed)
            if seed != 11:
                fit(name, arm, seed)
            evaluate(name, "test")
            metrics(name, None)
    for name in ("single", "mixed", "weighted"):
        evaluate(name, "test", TIMING)
        metrics(name, TIMING)


def fields():
    for arm in ("goal", "d0", "d8", "d9", "log", "wide"):
        fit(arm, arm)
        evaluate(arm, "test", FIELD)


def scale():
    for n in (4, 16, 32):
        name = "size" + str(n)
        fit(name, "timed", n=n)
        evaluate(name, "test")
    for skill in ("transfer", "wall", "detour"):
        name = "solo-" + skill
        fit(name, "timed", only=skill, epochs=64)
        evaluate(name, "test", [skill])
    fit("long", "timed", epochs=48)
    evaluate("long", "test")


def recover():
    net, cfg = load("timed")
    pool = [d["case"] for d in trials("train") if d["case"]["ordinal"] < 8]
    batch("student", pool, lambda c: Control(c, net, cfg), course)
    errors = [d for d in trials("student") if not d["success"]]
    cases = []
    for d in errors:
        for fraction in (0.25, 0.55):
            cases.append(dict(d["case"], switch=int(d["decisions"] * fraction)))

    def rescue(c):
        ctrl = Control(c, net, cfg)
        oracle = course.teacher(c)

        def act(c, s, h):
            if len(h) < c["switch"]:
                return ctrl(c, s, h)
            return oracle(c, s, h)

        return act

    batch("recovery", cases, rescue, course)
    fit("aggregate", "timed", extra="recovery")
    evaluate("aggregate", "test")
    counts = Counter(d["case"]["skill"] for d in errors)
    import random

    r = random.Random(311)
    for name in ("active", "uniform"):
        choices = list(counts) if name == "active" else course.CORE + ["channel", "detour"]
        weights = list(counts.values()) if name == "active" else None
        added = [course.make(k, "extra", i) for i, k in enumerate(r.choices(choices, weights, k=64))]
        batch(name, added, course.teacher, course)
        fit(name, "timed", extra=name)
        evaluate(name, "test")


def w5():
    c = next(trials("W0"))["case"]
    for name in ("timed", "gru", "local"):
        net, cfg = load(name)
        batch("W5-" + name, [c], lambda c: Control(dict(c, skill="swim"), net, cfg), real)
        batch(
            "W5-staged-" + name, [c], lambda c: Swim(c, 5, factory=lambda t: Control(t, net, cfg)), real
        )


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        {
            "screen": models.screen,
            "confirm": confirm,
            "fields": fields,
            "scale": scale,
            "recover": recover,
            "water": w5,
        }[stage]()
