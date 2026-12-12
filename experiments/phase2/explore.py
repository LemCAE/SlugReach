"""Directed native goal probes. Only the rule baseline receives curated maneuver labels."""
import argparse
import hashlib
import json
import math
from time import perf_counter

from simulator.bridge import RainWorldEnvironment
from . import real, skills
from .learn import controller, layout, load, potential, sample
from .native import ENDPOINT, ROOT, ROOMS, head, read, run, save

METHODS = ("rule", "direct", "field", "timed", "search0", "search8", "search9", "hybrid")


def steer(delta):
    return 1 if delta > .32 else -1 if delta < -.32 else 0


def select(case, s, history):
    """Goal, body and terrain only. Re-evaluate at each decision."""
    kind, v, h, pairs, gravity = layout(case["room"])
    gx, gy = case["goal"]
    x, y = head(s)
    ix, iy = math.floor(x), math.floor(y)
    if gravity == 0:
        return "zero"
    if s["has_water"] and y < s["water_level"]/20+1.5:
        return "swim" if gy >= y-2 else "dive"
    if s["shortcut"] or any(math.dist((x, y), p) < 6 and math.dist((gx, gy), q) < 5
                            for pair in pairs for p, q in (pair, pair[::-1])):
        return "pipe"
    if s["body_mode"] == "CorridorClimb" or (sample(kind, ix, iy+1) == 1 and gy <= iy+1):
        return "tunnel" if gy <= iy+1 else "shaft"
    if gy > y+1:
        if sample(v, gx, gy):
            return "combo" if abs(gx+.5-x) > 3 and any(
                sample(kind, i, iy-1) == 0 for i in range(min(ix, gx), max(ix, gx))) else "pole"
        if sample(h, gx, gy):
            return "beam"
        if s["can_wall_jump"] or abs(x-gx) < 2:
            return "wall"
        return "ledge"
    if gy < y-2:
        return "drop"
    direction = steer(gx+.5-x)
    if direction and any(sample(kind, ix+i*direction, iy-1) != 1
                         for i in range(1, 4)) and iy <= gy:
        return "gap"
    return "walk" if direction >= 0 else "turn"


def ranked(case, version):
    # Rank legal motor options by the field at the intended waypoint, never by a
    # predicted physical outcome. All options remain available on later retries.
    x, y = case["spawn"]
    gx, gy = case["goal"]
    room = case["room"]
    p = potential(room, (gx, gy), version)
    kind, v, h, pairs, _ = layout(room)
    direction = steer(gx-x) or 1
    options = [("walk", (gx, y+1)), ("jump", (x+direction*3, y+3)),
               ("climb", (gx, min(gy, y+4))), ("crawl", (gx, y)),
               ("reverse", (x-direction*2, y+1))]
    for pair in pairs:
        for mouth, dest in (pair, pair[::-1]):
            if math.dist(mouth, (x, y)) <= 9:
                options.append(("pipe", mouth))
    def score(option):
        name, point = option
        px, py = point
        # Pipe mouth is a local waypoint. Prefer confirmed transport only when
        # the approach offers a nonzero signal and improves over current value.
        value = sample(p, px, py)
        if name == "pipe":
            return 1+value if value > sample(p, x, y) else value
        return value
    return sorted(options, key=score, reverse=True)


def option_policy(option, case):
    name, (px, py) = option
    gx, gy = case["goal"]
    grid = layout(case["room"])[0]

    def act(c, s, history):
        x, y = head(s)
        t = len(history)
        dx = steer(gx+.5-x)
        if s["shortcut"]:
            return {}
        if name == "pipe" and not any(f["shortcut"] for f, _ in history):
            # The open neighbor determines which direction enters a mouth.
            for ox, oy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                if sample(grid, px+ox, py+oy) in (0, 3):
                    ax = steer(px+ox+.5-x)
                    ay = steer(py+oy+.5-y)
                    if abs(x-px-ox-.5) < .65 and abs(y-py-oy-.5) < 1.1:
                        return dict(x=-ox, y=-oy)
                    return dict(x=ax, y=ay)
        if name == "reverse" and t < 6:
            return dict(x=-dx, y=1)
        if name == "crawl":
            return dict(x=dx, y=-1)
        if name == "climb":
            return dict(x=dx, y=1 if y < gy+.5 else 0, jump=t % 14 == 5 and not t < 4)
        if name == "jump" or name == "reverse":
            if s["can_wall_jump"]:
                return dict(x=steer(s["can_wall_jump"]), jump=not history[-1][1]["jump"] if history else True)
            return dict(x=dx, y=1 if t < 4 or gy > y+2 else 0, jump=5 <= t % 14 < 10)
        return dict(x=dx, y=1 if gy >= y+.4 else 0)
    return act


def attempts(method, case, models):
    if method == "rule":
        yield "rule", real.teacher if "source" in case else skills.teacher
        return
    if method in ("field", "direct", "timed", "hybrid"):
        net, meta = models["field" if method == "hybrid" else method]
        yield meta["name"], controller(net, meta["arm"], case, select)
    if method.startswith("search") or method == "hybrid":
        version = 9 if method == "hybrid" else int(method[-1])
        for option in ranked(case, version)[:2 if method == "hybrid" else 3]:
            yield option, option_policy(option, case)


def explore(folder, tasks, methods, direct, field):
    models = {"direct": load(direct), "field": load(field), "timed": load("timed11")}
    dest = ROOT/folder
    dest.mkdir(parents=True, exist_ok=True)
    records = []
    with RainWorldEnvironment(ENDPOINT) as env:
        env.set_mode("training")
        for task in tasks:
            module = real if "source" in task else skills
            for method in methods:
                start = perf_counter()
                total = 0
                evidence = []
                for n, (option, policy) in enumerate(attempts(method, task, models)):
                    path = dest/f"{task['room']}-{method}-{n}.json.gz"
                    if path.exists():
                        d = read(path)
                        if d["case"] != task or d["option"] != json.loads(json.dumps(option)):
                            raise ValueError("Stale trial "+str(path))
                    else:
                        d = run(env, task, module, policy)
                        d.update(option=option, method=method, index=len(records)*3+n)
                        save(path, d)
                    if module is real:
                        real.audit(d)
                    total += d["decisions"]
                    evidence.append(dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                         option=option, end=d["end"], decisions=d["decisions"],
                                         seconds=d["seconds"], policy_s=d["policy_s"]))
                    if d["success"]:
                        break
                row = dict(case=task, method=method, status=d["status"], game=d["game"],
                           commit=d["commit"], character=d["initial"]["character"], terrain=d["terrain"],
                           decisions=total, first=total if d["success"] else None, evidence=evidence,
                           wall_s=perf_counter()-start)
                records.append(row)
                print(task["room"], method, d["status"], total, flush=True)
                (dest/"routes.json").write_text(json.dumps(records, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("--split", choices=("valid", "test"), default="test")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--direct", default="local11")
    p.add_argument("--field", default="d911")
    a = p.parse_args()
    cases = ([c for c in skills.cases(ROOMS, a.split) if c["skill"] in ("gap", "pipe", "combo", "pole", "bend")]
             if a.synthetic else real.cases(ROOMS, a.split))
    explore(a.folder, cases, a.methods, a.direct, a.field)
