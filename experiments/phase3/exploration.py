"""Shared native evidence bank for single pass, search and offline retries."""

import argparse
import hashlib
import json

from . import models, rooms
from .agent import Agent
from .core import (
    ENDPOINT,
    ROOMS,
    ROOT,
    RainWorldEnvironment,
    batch,
    chain,
    explore,
    learn,
    native,
    read,
    real,
    record,
    run,
    trials,
)


def policy(c, mode, net, cfg):
    if mode in ("local11", "timed11"):
        old, cp = learn.load(mode)
        return learn.controller(old, cp["arm"], c, explore.select)
    if mode == "direct":
        ctrl = models.Control(dict(c, skill="walk"), net, cfg)
        return lambda c, s, h: ctrl(c, s, h, explore.select(c, s, h))
    if mode == "rule":
        return explore.option_policy(("jump", c["goal"]), c)
    return Agent(c["room"], c["goal"], net, cfg, c.get("soft", 50), mode == "A4")


def autonomy():
    net, cfg = models.load("timed")
    for mode in ("local11", "timed11", "direct", "A3", "A4"):
        factory = lambda c: policy(c, mode, net, cfg)
        batch("chain-" + mode, [d["case"] for d in native.trials("chain-expert")], factory, chain)
        tasks = [
            d["case"]
            for d in trials("test")
            if d["case"]["skill"]
            in ("pipe", "combo", "detour", "double", "channel", "shore", "transfer")
        ]
        batch("auto-" + mode, tasks, factory, real)


def recorder(env, c, i, dest, results, bank=None):
    def attempt(key, create):
        filename = c["source"] + "-" + key + ".json.gz"
        path = dest / filename
        if not path.exists():
            if bank is not None and (bank / filename).exists():
                d = read(bank / filename)
                d.update(reused=str(bank / filename))
                if d["case"] != c:
                    raise ValueError(bank / filename)
            else:
                ctrl = create()
                d = run(env, c, real, ctrl)
                if hasattr(ctrl, "log"):
                    for t, info in zip(
                        (t for t in d["steps"] if t["decision"] >= 0), ctrl.log, strict=True
                    ):
                        t["control"] = info
            d.update(index=i, method=key)
            record(path, d)
        d = read(path)
        if d["case"] != c:
            raise ValueError(path)
        real.audit(d)
        return dict(
            file=filename,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            decisions=d["decisions"],
            frames=d["frames"] - 20,
            status=d["status"],
            method=key,
            seconds=d["seconds"],
            failure=d["diagnostic"]["labels"],
        )

    def append(name, evidence, options=None):
        total = sum(t["decisions"] for t in evidence)
        status = evidence[-1]["status"]
        results.append(
            dict(
                case=c,
                method=name,
                evidence=evidence,
                status=status,
                options=options,
                decisions=total,
                first=total if status == "REACHABLE" else None,
            )
        )

    return attempt, append


def benchmark(split, search=True):
    net, cfg = models.load("timed")
    if split == "regression":
        tasks = [dict(c, limit=100) for c in real.cases(ROOMS)]
    else:
        tasks = [c for c in rooms.freeze() if c["split"] == split]
    dest = ROOT / ("rooms-" + split)
    dest.mkdir(exist_ok=True)
    results = []
    with RainWorldEnvironment(ENDPOINT) as env:
        env.set_mode("training")
        for i, c in enumerate(tasks):
            attempt, append = recorder(env, c, i, dest, results)
            for mode in ("rule", "local11", "timed11", "direct", "A3", "A4"):
                first = attempt(mode, lambda: policy(c, mode, net, cfg))
                append(mode, [first])
            if search:
                for method in ("plain", "d0", "d2", "d8", "d9", "hybrid"):
                    ranked = explore.ranked(c, 9 if method in ("plain", "hybrid") else int(method[1:]))
                    if method == "plain":
                        ranked.sort(
                            key=lambda o: ["walk", "jump", "climb", "crawl", "reverse", "pipe"].index(
                                o[0]
                            )
                        )
                    evidence = [first] if method == "hybrid" else []
                    for option in ranked:
                        if len(evidence) >= 2 or (evidence and evidence[-1]["status"] == "REACHABLE"):
                            break
                        key = "opt-%s-%d-%d" % (option[0], *option[1])
                        evidence.append(attempt(key, lambda: explore.option_policy(option, c)))
                    append(method, evidence)
            temp = dest / "routes.tmp"
            temp.write_text(json.dumps(results, indent=2))
            temp.replace(dest / "routes.json")
            print(split, i, c["source"], first["status"], flush=True)


def replay(split):
    source = ROOT / ("rooms-" + split)
    dest = ROOT / ("recheck-" + split)
    rows = json.loads((source / "routes.json").read_text())
    results = {}
    with RainWorldEnvironment(ENDPOINT) as env:
        env.set_mode("training")
        for row in rows:
            item = row["evidence"][-1]
            if item["status"] != "REACHABLE" or item["file"] in results:
                continue
            path = source / item["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
                raise ValueError(path)
            old = read(path)
            real.audit(old)
            keys = [t["action"] for t in old["steps"] if t["decision"] >= 0]
            target = dest / path.name
            if not target.exists():
                fresh = run(env, old["case"], real, lambda c, s, h: keys[len(h)], budget=len(keys))
                fresh.update(index=old["index"], origin=item["sha256"])
                record(target, fresh)
            fresh = read(target)
            real.audit(fresh)
            if fresh["origin"] != item["sha256"]:
                raise ValueError(target)

            def chunks(d):
                return [s["chunks"] for t in d["steps"] for s in t["frames"] if s]

            results[path.name] = dict(
                hit=fresh["success"],
                exact=chunks(old) == chunks(fresh),
                tick=fresh["success_tick"],
                original=old["success_tick"],
            )
    dest.mkdir(exist_ok=True)
    (dest / "replay.json").write_text(json.dumps(results, indent=2))
    print("replay", len(results), sum(v["exact"] for v in results.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stages", nargs="+")
    for stage in p.parse_args().stages:
        if stage == "auto":
            autonomy()
        elif stage.startswith("replay-"):
            replay(stage[7:])
        else:
            benchmark(stage)
