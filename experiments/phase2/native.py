"""Single-client native trials, with lossless per-frame evidence and a compact index."""
import gzip
import hashlib
import json
import subprocess
from functools import lru_cache
from pathlib import Path
from time import perf_counter

from simulator.bridge import RainWorldEnvironment, normalize_action

ROOT = Path("outputs/phase2")
ROOMS = Path("outputs/rooms")
ENDPOINT = ROOT / "endpoint.json"


@lru_cache
def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with gzip.open(tmp, "wt", compresslevel=2) as stream:
        json.dump(data, stream, separators=(",", ":"), allow_nan=False)
    tmp.replace(path)


def read(path):
    with gzip.open(path) as stream:
        return json.load(stream)


def head(s):
    p = s["chunks"][0]["position"]
    return p["x"]/20, p["y"]/20


def run(env, case, module, policy, *, k=2, budget=None):
    start = perf_counter()
    env.load_room(case["room"])
    state = env.reset(spawn=tuple(case["spawn"]), seed=case["seed"], items=case.get("items", []),
                      digital_axes=True)
    if state["tick"] or state["room"] != case["room"] or state["character"] != "White" or state["dead"]:
        raise RuntimeError("Unexpected reset")
    terrain = json.dumps(env.terrain(), sort_keys=True).encode()
    digest = hashlib.sha256(terrain).hexdigest()
    data = dict(initial=state, case=case, steps=[], terrain=digest, k=k, commit=revision(),
                game=env.status()["game_version"], mode="training", schema="native-v3", digital_axes=True)
    history = []
    elapsed = 0.
    hit = None
    end = "timeout"
    warm = [({}, 20), *case.get("prefix", [])]
    limit = min(case["limit"], budget) if budget is not None else case["limit"]
    controlled = 0
    for i in range(-len(warm), limit):
        if i < 0:
            action, ticks = warm[i]
        else:
            stamp = perf_counter()
            action = policy(case, state, history)
            ticks = k
            if k == "mixed":
                ticks = min(policy.duration, limit-controlled)
                if ticks not in (1, 2):
                    raise ValueError("Invalid mixed repeat")
            controlled += ticks
            elapsed += perf_counter()-stamp
        action = normalize_action(action)
        reply = env.step(action, ticks)
        frames = reply["frames"]
        if not frames or len(frames) != reply["actual_ticks"] or frames[-1] != reply["state"]:
            raise RuntimeError("Broken trace")
        data["steps"].append(dict(action=action, frames=frames, events=reply["events"],
                                  decision=i, requested_ticks=ticks))
        if i >= 0:
            history.append((state, action))
        for j, frame in enumerate(frames, 1):
            if frame is None and reply["termination"] == "player_missing":
                break
            if (frame["tick"] != state["tick"]+j or frame["game_clock"] != state["game_clock"]+j
                    or frame["requested"] != action or frame["room"] != case["room"]):
                raise RuntimeError("Clock, room or input mismatch")
            if i >= 0 and hit is None and not frame["dead"] and not frame["shortcut"] and module.success(case, frame, history):
                hit = frame["tick"]
        state = frames[-1]
        if hit is not None:
            end = "success"
            break
        if reply["termination"] != "tick_limit":
            end = reply["termination"]
            break
        if len(frames) != ticks:
            raise RuntimeError("Short native step")
        if k == "mixed" and controlled == limit:
            break
    count = sum(len(d["frames"]) for d in data["steps"])
    data.update(success=hit is not None, success_tick=hit, end=end, decisions=len(history),
                frames=count, seconds=perf_counter()-start, policy_s=elapsed,
                status="REACHABLE" if hit is not None else "UNKNOWN")
    return data


def trials(folder):
    for path in sorted((ROOT/folder).glob("*.json.gz")):
        yield read(path)


def batch(folder, cases, module, factory, *, k=2):
    dest = ROOT/folder
    dest.mkdir(parents=True, exist_ok=True)
    with RainWorldEnvironment(ENDPOINT) as env:
        env.set_mode("training")
        for index, case in enumerate(cases):
            path = dest/f"{index:03}-{case['skill']}.json.gz"
            if path.exists():
                if read(path)["case"] != json.loads(json.dumps(case)):
                    raise ValueError(f"Different case in {path}")
                continue
            print(folder, index, case["skill"], end=" ", flush=True)
            policy = factory(case)
            d = run(env, case, module, policy, k=k)
            d.update(experiment=folder, index=index)
            save(path, d)
            row = {key: value for key, value in d.items() if key not in ("steps", "initial")}
            with (dest/"index.jsonl").open("a") as stream:
                print(json.dumps(row), file=stream)
            print(d["end"], d["decisions"], flush=True)


if __name__ == "__main__":
    import argparse
    from importlib import import_module
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("split")
    p.add_argument("--real", action="store_true")
    p.add_argument("--only", nargs="+")
    p.add_argument("--k", type=int, default=2, choices=(1, 2))
    a = p.parse_args()
    mod = import_module("experiments.phase2." + ("real" if a.real else "skills"))
    tasks = mod.cases(ROOMS, a.split)
    if a.only:
        tasks = [c for c in tasks if c["skill"] in a.only]
    if a.k == 1:
        for task in tasks:
            task["limit"] *= 2
    batch(a.folder, tasks, mod, lambda c: mod.teacher, k=a.k)
