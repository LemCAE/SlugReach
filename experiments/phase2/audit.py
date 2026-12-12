"""Verify skills against per-frame evidence and compare repeated native traces."""
import json
from collections import Counter

from . import skills
from .native import ROOT, head, trials
from .results import check


def verify(d):
    check(d)
    history = []
    hit = None
    c = d["case"]
    s = d["initial"]
    for step in d["steps"]:
        if step["decision"] >= 0:
            history.append((s, step["action"]))
            for f in step["frames"]:
                if hit is None and skills.success(c, f, history):
                    hit = f["tick"]
        s = step["frames"][-1]
    if hit != d["success_tick"] or d["success"] != (hit is not None):
        raise ValueError((c, hit))
    if not d["success"]:
        return {}
    frames = [f for step in d["steps"] if step["decision"] >= 0 for f in step["frames"]]
    animations = {f["animation"] for f in frames}
    evidence = {}
    if c["skill"] == "wall":
        launches = [(f["tick"], f["can_wall_jump"], f["chunks"][0]["velocity"]["y"])
                    for i, f in enumerate(frames) if i and f["input"]["jump"]
                    and not frames[i-1]["input"]["jump"] and f["can_wall_jump"]]
        evidence.update(launches=launches, wall_slide=any(f["wall_slide"] for f in frames))
    elif c["skill"] == "ledge":
        evidence.update(grab="LedgeGrab" in animations, crawl="LedgeCrawl" in animations)
    elif c["skill"] == "throw":
        evidence.update(thrown=[f["thrown"] for f in frames if f["thrown"]])
    elif c["skill"] == "pipe":
        evidence.update(entry=[f["tick"] for f in frames if f["shortcut_enter"]],
                        exit=[f["tick"] for f in frames if f["shortcut_exit"]])
    return evidence


def main():
    records = {}
    for prefix in ("expert", "local11", "d911", "dag11", "timed11"):
        for split in ("train", "valid", "test", "stress", "clean"):
            name = prefix+"-"+split
            if (ROOT/name).exists():
                records[name] = {d["case"]["room"]: verify(d) for d in trials(name)}
    repeats = Counter()
    for arm in ("local11", "d911"):
        for split in ("test", "stress"):
            original = {d["case"]["room"]: d for d in trials(arm+"-"+split)}
            for d in trials(arm+"-"+split+"-paired"):
                prev = original[d["case"]["room"]]
                if prev["case"] != d["case"]:
                    raise ValueError(d["case"])
                def chunks(row):
                    return [f["chunks"] for step in row["steps"] for f in step["frames"]]
                repeats["trials"] += 1
                repeats["same_success"] += prev["success"] == d["success"]
                repeats["same_chunks"] += chunks(prev) == chunks(d)
    print(sum(map(len, records.values())), repeats)
    (ROOT/"audit.json").write_text(json.dumps(dict(records=records, repeats=repeats), indent=2))


if __name__ == "__main__":
    main()
