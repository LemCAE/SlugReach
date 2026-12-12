"""Estimate the conditional utility of motor options from prior native attempts."""

import json
from math import dist, log1p

import torch
from torch import nn
from torch.nn import functional as F

from .core import ROOT, digest, explore, head, learn, native, read

OPTIONS = ("walk", "jump", "crawl", "climb", "reverse", "pipe")
DEST = ROOT / "ranker.pt"


def features(c, option):
    name, (u, v) = option
    x, y = c["spawn"]
    a, b = c["goal"]
    tiles, poles, beams, pairs, g = learn.layout(c["room"])
    row = [1.0 * (name == k) for k in OPTIONS]
    row += [
        (a - x) / 10,
        (b - y) / 10,
        (u - x) / 10,
        (v - y) / 10,
        dist((x, y), (a, b)) / 20,
        g,
        float(c.get("water_tile", -1) >= y - 1),
        float(bool(pairs)),
    ]
    for i, j in ((x, y), (a, b)):
        row += [
            float(learn.sample(tiles, i + dx, j + dy) == 1)
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1))
        ]
        row += [learn.sample(poles, i, j), learn.sample(beams, i, j)]
    return row


def observations():
    used = set()
    for folder in ("rooms-valid", "d9-regression"):
        for path in sorted((ROOT / folder).glob("*.json.gz")):
            if folder == "rooms-valid" and "-opt-" not in path.name:
                continue
            d = read(path)
            c = d["case"]
            if folder == "rooms-valid":
                name = d["method"].split("-")[1]
                option = next(
                    o for o in explore.ranked(c, 9) if "opt-%s-%d-%d" % (o[0], *o[1]) == d["method"]
                )
            else:
                option = d["option"]
                name = option[0]
            key = (c["room"], name, tuple(option[1]))
            if key in used:
                continue
            used.add(key)
            last = d["steps"][-1]["frames"][-1]
            if last is None:
                continue
            before = head(d["steps"][0]["frames"][-1])
            progress = dist(before, c["goal"]) - dist(head(last), c["goal"])
            yield [
                features(c, option),
                [float(d["success"]), d["decisions"] / c["limit"], progress / 10],
                key,
            ]


def network(size):
    return nn.Sequential(nn.Linear(size, 16), nn.Tanh(), nn.Linear(16, 3))


def fit():
    examples = list(observations())
    x = torch.tensor([r[0] for r in examples])
    y = torch.tensor([r[1] for r in examples])
    torch.manual_seed(317)
    model = network(x.size(1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1)
    curve = []
    for _ in range(80):
        pred = model(x)
        loss = F.binary_cross_entropy_with_logits(pred[:, 0], y[:, 0]) + F.smooth_l1_loss(
            pred[:, 1:], y[:, 1:]
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        curve.append(float(loss.detach()))
    config = dict(
        schema="options-v1",
        inputs=x.size(1),
        samples=len(examples),
        seed=317,
        lr=0.01,
        decay=0.1,
        hash=digest(examples),
        curve=curve,
        commit=native.revision(),
    )
    torch.save(
        dict(
            config=config,
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            rng=torch.get_rng_state(),
        ),
        DEST,
    )
    DEST.with_suffix(".json").write_text(json.dumps(dict(config, examples=examples)))
    print(len(examples), curve[0], curve[-1])


def load():
    cp = torch.load(DEST, weights_only=True)
    net = network(cp["config"]["inputs"])
    net.load_state_dict(cp["model"])
    return net


@torch.no_grad()
def rank(c, net, combine):
    options = explore.ranked(c, 9)
    p = learn.potential(c["room"], tuple(c["goal"]), 9)
    preds = net(torch.tensor([features(c, o) for o in options]))
    rows = []
    for (name, point), pred in zip(options, preds):
        hit, cost, gain = float(pred[0].sigmoid()), float(pred[1]), float(pred[2])
        phi = learn.sample(p, *point)
        score = hit + 0.12 * gain - 0.05 * cost
        if combine:
            score += 0.2 * log1p(100 * phi)
            if name == "pipe" and phi > learn.sample(p, *c["spawn"]):
                score += 1
        rows.append(
            dict(
                option=[name, list(point)],
                pred_hit=hit,
                pred_fraction=cost,
                pred_gain=gain,
                phi=phi,
                score=score,
            )
        )
    return sorted(rows, key=lambda r: r["score"], reverse=True)


if __name__ == "__main__":
    fit()
