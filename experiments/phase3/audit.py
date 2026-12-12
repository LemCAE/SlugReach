"""Verify recorded physical steps, rewards, route receipts, datasets and checkpoint integrity."""

import argparse
import json
import math
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import torch

from experiments.phase2 import catalogue, chain
from experiments.phase2.rl import ALPHA, GAMMA, phi

from . import course, models
from .core import ROOMS, ROOT, digest, learn, native, read, real


def check(ok, message):
    if not ok:
        raise ValueError(message)


def signature(d):
    s = d["initial"]
    txt = (ROOMS / d["case"]["room"]).with_suffix(".txt").read_text().splitlines()
    return digest([d["terrain"], txt[1], txt[11], s["gravity"], s["character"], s["held"]])


def verifier(group, d):
    c = d["case"]
    if "source" in c or group.startswith(("auto-", "infer-", "fork-", "join-")):
        return real
    if c["skill"] == "chain":
        return chain
    return course


def audit_trial(path, d):
    c, s = d["case"], d["initial"]
    key = path.parent.name
    check(
        d["game"] == "v1.11.8"
        and d["digital_axes"]
        and s["tick"] == 0
        and s["character"] == "White"
        and not s["dead"]
        and s["room"] == c["room"],
        path,
    )
    if "environment" in d:
        check(signature(d) == d["environment"], path)
    if "source" in c:
        real.audit(d)
    module = verifier(key, d)
    rl = "bootstrap" in d
    if rl:
        check(
            math.isfinite(d["bootstrap"]) and (d["end"] in ("timeout", "cut") or d["bootstrap"] == 0),
            path,
        )
    if "reused" in d:
        original = read(Path(d["reused"]))
        check(
            all(d[k] == original[k] for k in ("initial", "steps", "case", "success_tick", "status")),
            path,
        )
    p = learn.potential(c["room"], tuple(c["goal"]), 9) if rl and d["version"] == 9 else None
    history = []
    hit = None
    ticks = controlled = 0
    for step in d["steps"]:
        a = step["action"]
        active = step["decision"] >= 0
        check(0 < len(step["frames"]) <= step["requested_ticks"], path)
        if active:
            check(step["requested_ticks"] in ((1, 2) if d["k"] == "mixed" else (d["k"],)), path)
            check(step["decision"] == len(history) and a in learn.KEYS, path)
            history.append((s, a))
            controlled += len(step["frames"])
        before = s
        for frame in step["frames"]:
            ticks += 1
            if frame is None:
                check(ticks == d["frames"] and d["end"] == "player_missing", path)
                continue
            check(
                frame["tick"] == ticks
                and frame["game_clock"] == d["initial"]["game_clock"] + ticks
                and frame["requested"] == a
                and frame["room"] == c["room"],
                path,
            )
            if (
                active
                and hit is None
                and not frame["shortcut"]
                and not frame["dead"]
                and module.success(c, frame, history)
            ):
                hit = ticks
            s = frame
        if rl and active:
            last = len(history) == d["decisions"]
            g = 0 if last and d["end"] not in ("timeout", "cut") else GAMMA ** (len(step["frames"]) / 2)
            check(step["discount"] == g and step["raw"] == float(last and d["success"]), path)
            check(abs(step["shaping"] - ALPHA * (g * phi(p, s) - phi(p, before))) < 1e-9, path)
    check(
        d["frames"] == ticks
        and d["decisions"] == len(history)
        and hit == d["success_tick"]
        and d["success"] == (hit is not None)
        and d["status"] == ("REACHABLE" if hit else "UNKNOWN"),
        path,
    )
    check(controlled <= c["limit"] * (2 if d["k"] == 2 else 1), path)
    return controlled


def segments(d):
    """Record segment boundaries, observations and measured transition outcomes."""
    steps = [t for t in d["steps"] if t["decision"] >= 0]
    if not steps or not any("control" in t for t in steps):
        return
    before = [t["frames"][-1] for t in d["steps"] if t["decision"] < 0][-1]
    i = 0
    while i < len(steps):
        info = steps[i]["control"]
        label = (info.get("skill"), info.get("target", d["case"]["goal"]))
        end = i + 1
        while end < len(steps):
            ctrl = steps[end]["control"]
            if (ctrl.get("skill"), ctrl.get("target", d["case"]["goal"])) != label:
                break
            end += 1
        after = steps[end - 1]["frames"][-1]
        goal = [z + 0.5 for z in label[1]]
        yield dict(
            start=i,
            stop=end,
            skill=label[0],
            target=label[1],
            start_tick=before["tick"],
            end_tick=after["tick"] if after else None,
            from_xy=native.head(before),
            to_xy=native.head(after) if after else None,
            before=before["animation"],
            after=after["animation"] if after else None,
            distance_before=math.dist(native.head(before), goal),
            distance_after=math.dist(native.head(after), goal) if after else None,
            termination=d["end"] if end == len(steps) else steps[end]["control"].get("reason", "stage"),
        )
        i = end
        before = after


def audit_folder(folder):
    group = folder.name
    idx = folder / "index.jsonl"
    rows = [json.loads(line) for line in idx.read_text().splitlines()] if idx.exists() else []
    paths = sorted(folder.glob("*.json.gz"))
    counters = Counter()
    if idx.exists():
        check(len(paths) == len(rows), idx)
    curve = folder / "curve.json"
    if curve.exists():
        meta = json.loads(curve.read_text())
        cp = torch.load(folder / "latest.pt", weights_only=True)
        check(
            cp["curve"] == meta["curve"] and len(cp["optimizer"]["state"]) > 0 and cp["rng"].numel() > 0,
            curve,
        )
        for row in meta["curve"]:
            check(
                row["decisions"] == 512
                and row["updates"] == 12
                and row["logp_error"] <= 1e-4
                and math.isfinite(row["kl"])
                and row["grad"] > 0
                and row["delta"] > 0,
                curve,
            )
        check(sum(len(r["episodes"]) for r in meta["curve"]) == len(paths), curve)
    logs = []
    for i, path in enumerate(paths):
        d = read(path)
        controlled = audit_trial(path, d)
        if rows:
            check(rows[i] == {k: v for k, v in d.items() if k not in ("initial", "steps")}, path)
        if curve.exists():
            r, j = map(int, path.name.split(".")[0].split("-"))
            ep = meta["curve"][r]["episodes"][j]
            check(
                ep["room"] == d["case"]["room"]
                and ep["frames"] == controlled
                and ep["end"] == d["end"]
                and ep["n"] == d["decisions"],
                path,
            )
        counters.update(
            episodes=1,
            hits=int(d["success"]),
            frames=d["frames"],
            controlled=controlled,
            decisions=d["decisions"],
            policy_s=d["policy_s"],
            seconds=d["seconds"],
            oxygen=int("air_in_lungs" in d["initial"]),
            reused=int("reused" in d),
        )
        if group.startswith(("rooms-", "auto-", "chain-", "join-", "W", "wet-", "infer-")):
            for event in segments(d):
                logs.append(json.dumps(dict(file=path.name, **event)))
    if logs:
        (folder / "segments.jsonl").write_text("\n".join(logs) + "\n")
    if (folder / "routes.json").exists():
        routes = json.loads((folder / "routes.json").read_text())
        for row in routes:
            for item in row["evidence"]:
                path = folder / item["file"]
                d = read(path)
                check(
                    catalogue.digest(path) == item["sha256"]
                    and d["case"] == row["case"]
                    and d["decisions"] == item["decisions"],
                    path,
                )
            check(
                d["status"] == row["status"]
                and row["decisions"] == sum(t["decisions"] for t in row["evidence"]),
                folder,
            )
    return dict(counters)


def audit_all():
    groups = {}
    for folder in sorted(ROOT.iterdir()):
        if folder.is_dir() and next(folder.glob("*.json.gz"), None):
            groups[folder.name] = audit_folder(folder)
            print(folder.name, groups[folder.name]["episodes"], flush=True)
    for cp in sorted((ROOT / "models").glob("*.pt")):
        _, cfg = models.load(cp.stem)
        meta = torch.load(cp, weights_only=True)
        check(
            meta["opt"]["state"]
            and meta["rng"].numel() > 0
            and cfg == json.loads(cp.with_suffix(".json").read_text())["config"],
            cp,
        )
    for split in (
        "valid",
        "test",
        "regression",
        "valid-advanced",
        "test-advanced",
        "valid-compose",
        "test-compose",
    ):
        folder = ROOT / ("rooms-" + split)
        routes = json.loads((folder / "routes.json").read_text())
        seen = set()
        for row in routes:
            seen.add(row["case"]["terrain_sha256"])
            if row["status"] != "REACHABLE":
                continue
            name = row["evidence"][-1]["file"]
            dest = ROOT / ("recheck-" + split)
            old, new = read(folder / name), read(dest / name)
            receipt = json.loads((dest / "replay.json").read_text())[name]
            check(new["origin"] == catalogue.digest(folder / name), name)

            def chunks(d):
                return [s["chunks"] for t in d["steps"] for s in t["frames"] if s]

            check(
                (chunks(old) == chunks(new)) == receipt["exact"] and receipt["hit"] == new["success"],
                name,
            )
            check(old["case"] == new["case"] and len(new["steps"]) <= len(old["steps"]), name)
            for a, b in zip(old["steps"], new["steps"]):
                check(a["action"] == b["action"] and a["requested_ticks"] == b["requested_ticks"], name)
        check(len(seen) == {"valid": 20, "test": 60, "regression": 12}[split.split("-")[0]], split)
    (ROOT / "audit.json").write_text(json.dumps(groups, indent=2))


def manifest():
    sources = catalogue.source_digests()
    sources["experiments/records.py"] = catalogue.digest(Path("experiments/records.py"))
    for folder in ("experiments/phase3", "simulator/mod"):
        for path in Path(folder).iterdir():
            if path.suffix in (".py", ".cs", ".csproj", ".json"):
                sources[path.as_posix()] = catalogue.digest(path)
    for runtime in ("game", "game-water"):
        path = Path(str(catalogue.MOD).replace("game", runtime, 1))
        sources[path.as_posix()] = catalogue.digest(path)
    assets = {}
    for path in sorted(ROOT.rglob("*")):
        if (
            path.is_file()
            and path.name not in ("catalogue.json", "endpoint.json", "unity-player.log")
            and path.suffix in (".gz", ".json", ".jsonl", ".html", ".pt", ".csv", ".png", ".log")
        ):
            assets[path.relative_to(ROOT).as_posix()] = dict(
                bytes=path.stat().st_size, sha256=catalogue.digest(path)
            )
    return dict(
        schema="phase3-v1",
        git=native.revision(),
        python=platform.python_version(),
        packages={p: version(p) for p in catalogue.PACKAGES},
        source_sha256=sources,
        assets=assets,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=["audit", "manifest", "verify"])
    op = parser.parse_args().op
    if op == "audit":
        audit_all()
    elif op == "manifest":
        (ROOT / "catalogue.json").write_text(json.dumps(manifest(), indent=2))
    else:
        old = json.loads((ROOT / "catalogue.json").read_text())
        current = manifest()
        for k in ("source_sha256", "assets", "packages", "python"):
            check(old[k] == current[k], k)
        print(len(old["assets"]), sum(p["bytes"] for p in old["assets"].values()))
