"""Phase 3 trial indexing, calibration and post-hoc diagnostics."""

import hashlib
import json
import math
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.phase2 import chain, explore, learn, native, real, skills
from experiments.phase2.native import ROOMS, head, read, run, save
from simulator.bridge import RainWorldEnvironment

ROOT = Path("outputs/phase3")
ENDPOINT = ROOT / ("water-bridge" if os.getenv("SLUGREACH_P3_WATER") == "1" else "") / "endpoint.json"


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def distance(c):
    return math.dist(c["spawn"], c["goal"])


@lru_cache
def calibration():
    rates = defaultdict(list)
    for d in native.trials("expert-train"):
        if d["success"]:
            c = d["case"]
            rates[c["skill"]].append((d["decisions"] - 8) / max(distance(c), 2))
    return {k: float(np.quantile(v, 0.9)) for k, v in rates.items()}


def adapt(c):
    estimate = 8 + calibration()[c["skill"]] * max(2, distance(c))
    return dict(c, fixed=c["limit"], limit=max(c["limit"], min(180, math.ceil(estimate * 1.35))))


def diagnose(d):
    steps = [t for t in d["steps"] if t["decision"] >= 0]
    states = [s for t in steps for s in t["frames"] if s]
    if not states:
        return dict(labels=["ENVIRONMENT_ERROR"])
    xy = np.array(list(map(head, states)))
    delta = np.diff(xy[-32:], axis=0)
    goal = np.array(d["case"]["goal"]) + 0.5
    gain = np.linalg.norm(xy[-32:][0] - goal) - np.linalg.norm(xy[-1] - goal)
    travel = np.linalg.norm(delta, axis=1).sum()
    beams = sum("Beam" in s["animation"] for s in states)
    jumps = [
        s["tick"]
        for s, prev in zip(states, [None] + states[:-1])
        if s["requested"]["jump"] and not (prev and prev["requested"]["jump"])
    ]
    labels = []
    if not d["success"]:
        if states[-1]["dead"]:
            labels.append("PHYSICAL_DEATH")
        elif d["end"] != "timeout":
            labels.append("ENVIRONMENT_ERROR")
        elif gain > 0.45:
            labels.append("TIMEOUT_PROGRESSING")
        elif gain < -0.8:
            labels.append("WRONG_DIRECTION")
        elif travel > 3 and np.linalg.norm(delta.sum(0)) < travel / 3:
            labels.append("TIMEOUT_OSCILLATING")
        else:
            labels.append("TIMEOUT_STALLED")
        skill = d["case"]["skill"]
        if skill in ("transfer", "pole", "beam") and not beams:
            labels.append("SKILL_PRECONDITION_FAILURE")
        if skill in ("jump", "pounce", "wall", "transfer") and (
            not jumps or beams or any(s["can_jump"] or s["can_wall_jump"] for s in states)
        ):
            labels.append("TIMING_FAILURE")
        if np.min(np.linalg.norm(xy - goal, axis=1)) < 1:
            labels.append("SKILL_TERMINATION_FAILURE")
    return dict(
        labels=labels,
        gain=float(gain),
        travel=float(travel),
        presses=jumps,
        beam_frames=beams,
        peak_charge=max(s["charge"] for s in states),
        contact_frames=sum(any(b["contact_y"] for b in s["chunks"]) for s in states),
    )


def trials(folder):
    for p in sorted((ROOT / folder).glob("*.json.gz")):
        yield read(p)


def record(path, d):
    s = d["initial"]
    txt = (ROOMS / d["case"]["room"]).with_suffix(".txt").read_text().splitlines()
    d.update(
        environment=digest([d["terrain"], txt[1], txt[11], s["gravity"], s["character"], s["held"]]),
        diagnostic=diagnose(d),
        experiment=path.parent.name,
    )
    save(path, d)


def index(folder, *, root=None):
    dest = (ROOT if root is None else root) / folder
    rows = [{k: v for k, v in read(p).items() if k not in ("initial", "steps")}
            for p in sorted(dest.glob("*.json.gz"))]
    temp = dest / "index.part"
    temp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    temp.replace(dest / "index.jsonl")
    print(folder, sum(r["success"] for r in rows), len(rows), flush=True)


def batch(folder, cases, factory, module=skills, k=2, *, root=None, endpoint=None):
    dest = (ROOT if root is None else root) / folder
    dest.mkdir(parents=True, exist_ok=True)
    with RainWorldEnvironment(ENDPOINT if endpoint is None else endpoint) as env:
        env.set_mode("training")
        for i, c in enumerate(cases):
            path = dest / f"{i:04}-{c['skill']}.json.gz"
            if path.exists():
                old = read(path)
                if old["case"] != c or old["k"] != k:
                    raise ValueError(path)
                continue
            act = factory(c)
            d = run(env, c, module, act, k=k)
            if hasattr(act, "log"):
                for step, info in zip(
                    (t for t in d["steps"] if t["decision"] >= 0), act.log, strict=True
                ):
                    step["control"] = info
            d.update(index=i)
            record(path, d)
            if i % 50 == 0:
                print(folder, i, d["end"], flush=True)
    index(folder, root=root)


def baseline():
    (ROOT / "rates.json").write_text(json.dumps(calibration(), indent=2))
    tasks = [d["case"] for d in native.trials("expert-test")]
    for name in ("teacher", "local11", "timed11"):
        if name == "teacher":
            factory = lambda c: skills.teacher
        else:
            net, cp = learn.load(name)
            factory = lambda c: learn.controller(net, cp["arm"], c)
            batch(
                name + "-chain",
                [d["case"] for d in native.trials("chain-expert")],
                lambda c: chain.policy(c, name, net, cp["arm"]),
                chain,
            )
        batch(name + "-fixed", tasks, factory)
        batch(name + "-adaptive", list(map(adapt, tasks)), factory)
    explore.ROOT, explore.ENDPOINT = ROOT, ENDPOINT
    explore.explore("d9-regression", real.cases(ROOMS), ["search9"], "local11", "d911")


if __name__ == "__main__":
    baseline()
