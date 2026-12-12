"""Build focused Phase 3 pages using the shared native player."""

import argparse
import json
from pathlib import Path

from experiments.phase2 import review

from .core import ROOT


def build(name, groups, include=None, *, output=None):
    folders = [str((ROOT / group).resolve()) for group in groups]
    data = review.load_data(folders, include)
    for t in data["trials"]:
        t["group"] = Path(t["group"]).name
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    out = output if output is not None else ROOT / (name + ".html")
    out.write_text(review.PAGE.replace("__DATA__", payload), encoding="utf-8")
    print(name, len(data["trials"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="*")
    p.add_argument("--name", default="review")
    args = p.parse_args()
    if args.groups:
        build(args.name, args.groups)
    else:
        build(
            "water",
            ["W" + str(i) for i in range(5)]
            + [
                "W5-timed",
                "W5-local",
                "W5-gru",
                "wet-GW",
                "wet-0-diver",
                "wet-0-teacher",
                "wet-0-direct",
                "wet-245-diver",
                "wet-245-direct",
            ],
        )
        build(
            "budgets",
            [k + "-" + arm for k in ("teacher", "local11", "timed11") for arm in ("fixed", "adaptive")],
        )
        build("timing", ["test", "timed-test", "gru-test", "mixed-test", "single-test", "weighted-test"])
        build("joint", ["auto-A3", "auto-A4", "auto-topology", "auto-learned", "chain-A3"])
        build(
            "composition",
            [
                "join-A4",
                "join-topology",
                "join-compose",
                "fork-d0",
                "fork-d9",
                "fork-rank",
                "fork-blend",
            ],
        )
        build(
            "real",
            ["rooms-test", "rooms-test-advanced", "rooms-test-compose"],
            lambda t: "reused" not in t and (t["success"] or t["method"] in ("A4", "topology")),
        )
