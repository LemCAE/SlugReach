"""Replay exact recorded C6 inputs, reporting any drift separately from goal hits."""
import argparse
import hashlib
import json
from pathlib import Path

from simulator.bridge import RainWorldEnvironment
from . import real
from .native import ROOT, ENDPOINT, ROOMS, read, run, save


def replay(folder, method):
    source = ROOT/folder
    dest = ROOT/f"replay-{folder}-{method}"
    rows = json.loads((source/"routes.json").read_text())
    selected = [r for r in rows if r["method"] == method and r["status"] == "REACHABLE"]
    if not selected:
        raise ValueError("No successful recordings")
    cases = {c["room"]: c for c in real.cases(ROOMS, selected[0]["case"]["split"])}
    results = []
    with RainWorldEnvironment(ENDPOINT) as env:
        env.set_mode("training")
        for row in selected:
            evidence = row["evidence"][-1]
            path = source/evidence["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != evidence["sha256"]:
                raise ValueError(path)
            old = read(path)
            real.audit(old)
            case = cases[old["case"]["room"]]
            if case != old["case"]:
                raise ValueError("Case mismatch")
            actions = [step["action"] for step in old["steps"] if step["decision"] >= 0]
            fresh = run(env, case, real, lambda c, s, h: actions[len(h)], budget=len(actions))
            real.audit(fresh)
            def chunks(d):
                return [f["chunks"] for step in d["steps"] for f in step["frames"]]
            results.append(dict(source=case["source"], original=old["success_tick"],
                                replay=fresh["success_tick"], status=fresh["status"],
                                exact=chunks(old) == chunks(fresh)))
            fresh.update(index=len(results)-1, origin=str(path))
            save(dest/path.name, fresh)
    (dest/"replay.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", default="c6")
    p.add_argument("--method", default="hybrid")
    replay(**vars(p.parse_args()))
