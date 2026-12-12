"""Evaluate learned options, topology guidance and rankers on the same physical probes."""

import argparse
import json

import torch

from . import course, models, ranking, rooms, selector
from .core import (
    ENDPOINT,
    ROOT,
    RainWorldEnvironment,
    batch,
    explore,
    real,
    trials,
)
from .exploration import policy, recorder
from .navigator import Navigator


def rule(c):
    # The Phase 2 teacher requires a maneuver hint. Infer one without a room label.
    def act(c, s, h):
        tag = explore.select(c, s, h)
        label = {
            "pole": "vertical",
            "beam": "horizontal",
            "combo": "combo",
            "zero": "zero",
            "shaft": "wall",
            "tunnel": "narrow",
            "wall": "wall",
            "dive": "water",
            "swim": "water",
        }.get(tag, "flat")
        task = dict(c, skill=label, beam_x=c["goal"][0])
        return real.teacher(task, s, h)

    return act


def factory(mode, net, cfg, chooser):
    def build(c):
        if mode == "learned":
            return selector.LearnedAgent(c["room"], c["goal"], net, cfg, chooser)
        if mode == "topology":
            return Navigator(c["room"], c["goal"], net, cfg)
        if mode == "baseline":
            return rule(c)
        if mode == "noid":
            return models.Control(dict(c, skill="walk"), net, cfg)
        if mode in ("active", "long"):
            return policy(c, "direct", net, cfg)
        raise KeyError(mode)

    return build


def autonomous():
    net, cfg = models.load("timed")
    chooser = selector.load()
    tasks = [d["case"] for d in trials("auto-A3")]
    for mode in ("learned", "topology", "noid"):
        if mode == "noid":
            net, cfg = models.load("noid")
        batch("auto-" + mode, tasks, factory(mode, net, cfg, chooser), real)
    rows = []
    for d in trials("test"):
        c = d["case"]
        start = [t for t in d["steps"] if t["decision"] < 0][-1]["frames"][-1]
        logits = chooser(torch.from_numpy(selector.observation(c, start)))
        rows.append(
            dict(
                room=c["room"],
                skill=c["skill"],
                truth="water" if c["skill"] in course.WATER else c["skill"],
                choice=selector.ACTIONS[int(logits.argmax())],
            )
        )
    (ROOT / "classification.json").write_text(json.dumps(rows))


def benchmark(split):
    # Reuse an existing recording for the same deterministic candidate, even on failure.
    bank = ROOT / ("rooms-" + split)
    dest = ROOT / ("rooms-" + split + "-advanced")
    dest.mkdir(exist_ok=True)
    tasks = [c for c in rooms.freeze() if c["split"] == split]
    net, cfg = models.load("timed")
    motors = {name: models.load(name) for name in ("long", "active", "noid")}
    chooser = selector.load()
    ranker = ranking.load()
    results = []
    with RainWorldEnvironment(ENDPOINT) as env:
        env.set_mode("training")
        for i, c in enumerate(tasks):
            attempt, append = recorder(env, c, i, dest, results, bank)
            for mode in ("baseline", "long", "active", "noid", "learned", "topology"):
                motor = motors.get(mode, (net, cfg))
                build = factory(mode, *motor, chooser)
                first = attempt(mode, lambda: build(c))
                append(mode, [first])
            a4 = attempt("A4", lambda: policy(c, "A4", net, cfg))
            append("joint", [a4] if a4["status"] == "REACHABLE" else [a4, first])
            if split == "test":
                for combine in (False, True):
                    ranked = ranking.rank(c, ranker, combine)
                    evidence = []
                    for item in ranked[:2]:
                        option = item["option"]
                        key = "opt-%s-%d-%d" % (option[0], *option[1])
                        evidence.append(attempt(key, lambda: explore.option_policy(option, c)))
                        if evidence[-1]["status"] == "REACHABLE":
                            break
                    append("rank-d9" if combine else "rank", evidence, ranked)
            temp = dest / "routes.tmp"
            temp.write_text(json.dumps(results, indent=2))
            temp.replace(dest / "routes.json")
            print(split, i, c["source"], first["status"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", nargs="+", choices=["auto", "test", "valid"])
    for stage in p.parse_args().stage:
        if stage == "auto":
            autonomous()
        else:
            benchmark(stage)
