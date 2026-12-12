"""Behavior cloning of high-level options. Supervision never enters the policy input."""

import json
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import course
from .agent import Agent
from .core import ROOT, digest, head, learn, native, trials

ACTIONS = list(learn.SKILLS) + ["water"]
DEST = ROOT / "selector.pt"


def observation(c, s):
    # The hard-coded skill supplies the same constant for all rows.
    # Encode only the live state, final target and local terrain.
    x, y = head(s)
    gx, gy = c["goal"]
    k, v, h, pairs, g = learn.layout(c["room"])
    lo, hi = sorted((int(x), gx))
    iy = int(y)

    def strip(grid, j):
        return grid[max(0, min(j, len(grid) - 1)), max(lo, 0) : hi + 1]

    features = [
        learn.sample(v, gx, gy),
        learn.sample(h, gx, gy),
        len(pairs) > 0,
        np.any(strip(v, gy)),
        np.any(strip(h, gy)),
        np.any(strip(k, iy) == 1),
        np.any(strip(k, iy - 1) == 1),
        np.any(strip(k, iy - 2) == 0),
        np.any(strip(k, iy + 1) == 1),
    ]
    if s["has_water"]:
        level = int(s["water_level"] / 20)
        features += [np.any(strip(k, level) == 1), learn.sample(k, gx, level) == 1]
    else:
        features += [0.0, 0.0]
    body = learn.Encode(dict(room=c["room"], goal=c["goal"], skill="walk"), "local")(s, [])
    return np.concatenate([body, np.asarray(features, "f")])


def network(n):
    return nn.Sequential(nn.Linear(n, 64), nn.ReLU(), nn.Linear(64, len(ACTIONS)))


def examples():
    for ds in (native.trials("expert-train"), trials("train")):
        for d in ds:
            if not d["success"]:
                continue
            c = d["case"]
            label = "water" if c["skill"] in course.WATER else c["skill"]
            last = [t for t in d["steps"] if t["decision"] < 0][-1]["frames"][-1]
            yield observation(c, last), ACTIONS.index(label), c["room"]


def fit():
    start = perf_counter()
    x, y, rooms = zip(*examples())
    X, Y = torch.from_numpy(np.stack(x)), torch.tensor(y)
    torch.manual_seed(317)
    net = network(X.size(1))
    opt = torch.optim.AdamW(net.parameters(), lr=0.003)
    curve = []
    for epoch in range(48):
        for ids in torch.randperm(len(Y)).split(64):
            loss = F.cross_entropy(net(X[ids]), Y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            logits = net(X)
            curve.append(
                [float(F.cross_entropy(logits, Y)), float((logits.argmax(1) == Y).float().mean())]
            )
    cfg = dict(
        schema="selector-v1",
        size=X.size(1),
        curve=curve,
        seed=317,
        lr=0.003,
        samples=len(Y),
        batch=64,
        actions=ACTIONS,
        rooms=digest(rooms),
        seconds=perf_counter() - start,
        commit=native.revision(),
    )
    torch.save(
        dict(config=cfg, model=net.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state()), DEST
    )
    DEST.with_suffix(".json").write_text(json.dumps(cfg))
    print(len(Y), curve[-1])


def load():
    cp = torch.load(DEST, weights_only=True)
    if cp["config"]["actions"] != ACTIONS:
        raise ValueError("Selector vocabulary")
    net = network(cp["config"]["size"])
    net.load_state_dict(cp["model"])
    return net


class LearnedAgent(Agent):
    def __init__(self, room, goal, net, cfg, selector, **kwargs):
        super().__init__(room, goal, net, cfg, **kwargs)
        self.selector = selector

    @torch.no_grad()
    def choose(self, s, h):
        predicted = self.selector(torch.from_numpy(observation(self.c, s))).softmax(-1)
        self.candidates = [
            [ACTIONS[j], float(predicted[j])] for j in predicted.argsort(descending=True)[:4]
        ]
        choice = self.candidates[0][0]
        # A pipe requires a confirmed entry. Chains need an intermediate beam.
        if choice in ("combo", "transfer", "pipe"):
            return super().choose(s, h)
        if choice == "water" and not s["has_water"]:
            return super().choose(s, h)
        return choice, self.c["goal"]


if __name__ == "__main__":
    fit()
