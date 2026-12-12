"""Distill native wet-stage controls. Evaluate preset legal dive prefixes, never assign air."""

import json
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from . import core, course
from .core import ROOT, batch, digest, head, native, real, trials
from .models import Control, load
from .water import Swim

DEST = ROOT / "diver.pt"


def features(s, target):
    x, y = head(s)
    vx = s["chunks"][0]["velocity"]["x"]
    vy = s["chunks"][0]["velocity"]["y"]
    return torch.tensor(
        [
            target[0] + 0.5 - x,
            target[1] + 0.5 - y,
            vx / 5,
            vy / 5,
            (s["water_level"] / 20 - y) / 5,
            s["animation"] == "DeepSwim",
        ],
        dtype=torch.float,
    )


def network():
    return nn.Sequential(nn.Linear(6, 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh(), nn.Linear(32, 6))


def fit():
    start = perf_counter()
    x, y, sources = [], [], []
    for d in trials("train"):
        if d["case"]["skill"] not in course.WATER or not d["success"]:
            continue
        sources.append(d["environment"])
        s = d["initial"]
        for t in d["steps"]:
            if t["decision"] >= 0:
                x.append(features(s, t["control"]["target"]))
                y.append([1 + t["action"][k] for k in ("x", "y")])
            s = t["frames"][-1]
    x, y = torch.stack(x), torch.tensor(y)
    torch.manual_seed(317)
    net = network()
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    curve = []
    config = dict(
        seed=317,
        schema="dive-v1",
        lr=0.005,
        batch=128,
        decisions=len(y),
        episodes=len(sources),
        data=digest(sources),
    )
    elapsed = 0
    if DEST.exists():
        cp = torch.load(DEST, weights_only=True)
        if cp["meta"]["config"] != config:
            raise ValueError(DEST)
        net.load_state_dict(cp["model"])
        opt.load_state_dict(cp["opt"])
        torch.set_rng_state(cp["rng"])
        curve, elapsed = cp["meta"]["curve"], cp["meta"]["seconds"]
    for epoch in range(len(curve), 48):
        for ids in torch.randperm(len(y)).split(128):
            loss = F.cross_entropy(net(x[ids]).view(-1, 3), y[ids].flatten())
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            curve.append(float((net(x).view(-1, 2, 3).argmax(2) == y).all(dim=1).float().mean()))
        if (epoch + 1) % 8 == 0:
            meta = dict(
                config=config,
                seconds=elapsed + perf_counter() - start,
                curve=curve,
                commit=native.revision(),
            )
            torch.save(
                dict(meta=meta, model=net.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state()),
                DEST.with_suffix(".tmp"),
            )
            DEST.with_suffix(".tmp").replace(DEST)
            DEST.with_suffix(".json").write_text(json.dumps(meta))
    print(len(sources), len(y), curve[-1])
    return net


def diver(c, net):
    @torch.no_grad()
    def control(t, s, h):
        logits = net(features(s, t["goal"])).view(2, 3)
        x, y = logits.argmax(1).tolist()
        return dict(x=x - 1, y=y - 1)

    return Swim(c, 5, factory=lambda task: control)


def assess():
    core.ENDPOINT = ROOT / "water-bridge" / "endpoint.json"
    net = fit()
    motor, cfg = load("long")
    tasks = [d["case"] for d in trials("test") if d["case"]["skill"] in course.WATER]
    gw = next(trials("W0"))["case"]
    for t in (0, 120, 245):
        probes = [
            dict(c, prefix=c.get("prefix", []) + ([[dict(y=-1), t]] if t else []), dive_ticks=t)
            for c in tasks
        ]
        for label, factory in (
            ("teacher", lambda c: Swim(c)),
            ("diver", lambda c: diver(c, net)),
            ("direct", lambda c: Control(c, motor, cfg)),
        ):
            batch(f"wet-{t}-{label}", probes, factory, course)
    batch("wet-GW", [gw], lambda c: diver(c, net), real)
    report()


def report():
    rows = []
    for folder in sorted(ROOT.glob("wet-*")):
        for d in trials(folder.name):
            c = d["case"]
            states = [s for t in d["steps"] if t["decision"] >= 0 for s in t["frames"] if s]
            start = [t["frames"][-1] for t in d["steps"] if t["decision"] < 0][-1]
            rows.append(
                dict(
                    group=folder.name,
                    room=c["room"],
                    skill=c["skill"],
                    air=start["air_in_lungs"],
                    min_air=min(s["air_in_lungs"] for s in states),
                    exhausted=any(s["lungs_exhausted"] for s in states),
                    submerged=sum(s["head_submersion"] > 0.9 for s in states),
                    deep=sum(s["animation"] == "DeepSwim" for s in states),
                    success=d["success"],
                    end=d["end"],
                )
            )
    (ROOT / "oxygen.json").write_text(json.dumps(rows, indent=2))
    print(len(rows))


if __name__ == "__main__":
    assess()
