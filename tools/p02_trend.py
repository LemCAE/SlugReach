"""Join P02 raw soak calls with Unity unload records by reset marker."""
import argparse
import json
import re
from pathlib import Path
from statistics import median

from tools.p01 import summary


def marks(lines):
    current = None
    result = {}
    for line in lines:
        if line.startswith("SlugReach reset "):
            current = int(line.split()[-1])
        elif current is not None and "MarkObjects:" in line:
            match = re.search(r"MarkObjects: ([0-9.]+) ms", line)
            if match:
                result[current] = float(match[1])
                current = None
    return result


def analyze(path, through_progress=False):
    if through_progress:
        # An operator stopped this run. Only PROGRESS is emitted after the
        # entire 49-state comparison, WINDOW may fall in the middle of a call.
        with (path/"metrics.jsonl").open() as log:
            resources = [r for r in map(json.loads, log)
                         if r["stage"] == "soak" and r["event"] == "PROGRESS"]
        last = resources[-1]
        assert "errors=0" in last["message"] and last["decisions"] == 24*last["resets"]
        run = dict(resources=resources, resets=last["resets"], seconds=last["seconds"],
                   decisions_s=last["decisions"]/last["seconds"], errors=0)
    else:
        run = json.loads((path/"soak.json").read_text())
    with (path/"unity-player.log").open(encoding="utf-8", errors="replace") as log:
        unload = marks(log)
    episodes = []
    disconnects = set()
    with (path/"soak-requests.jsonl").open() as raw:
        for line in raw:
            if through_progress and len(episodes) == run["resets"] and len(row["steps"]) == 24:
                break
            call = json.loads(line)
            profile = call["profile"]
            disconnects.add(profile["disconnects"])
            if call["op"] == "reset":
                m = call["metrics"]
                row = dict(m, reset=call["wall_ms"], load=call["room_load_ms"],
                           switch=call["elapsed_ms"]-call["room_load_ms"],
                           ready=call["room_load_ms"]-m["construct_ms"], queue=profile["queue_ms"],
                           gc=profile["gc0_count"], steps=[], objects=profile["room_objects"],
                           entities=profile["abstract_entities"], players=profile["arena_players"])
                if m["id"] in unload:
                    row["mark"] = unload[m["id"]]
                episodes.append(row)
            elif call["op"] == "step":
                assert call["actual_ticks"] == 2
                row["steps"].append(call["wall_ms"])
    assert len(episodes) == run["resets"] and all(len(r["steps"]) == 24 for r in episodes)

    def window(batch):
        data = {k: median(r[k] for r in batch) for k in batch[0]
                if k not in ("steps", "mark")}
        marked = [r["mark"] for r in batch if "mark" in r]
        return dict(data, first=batch[0]["id"], last=batch[-1]["id"],
                    mark=median(marked) if marked else None, matched=len(marked),
                    step=median(v for r in batch for v in r["steps"]))

    resources = run["resources"]
    # Select full 5-minute boundaries using the last completed periodic sample.
    checkpoints = []
    for end in range(300, int(run["seconds"])+1, 300):
        point = max((r for r in resources if r["seconds"] <= end), key=lambda r: r["seconds"])
        n = point["resets"]
        checkpoints.append(dict(seconds=point["seconds"], n=n, decisions_s=point["decisions"]/point["seconds"],
                                trailing=window(episodes[max(0, n-50):n])))
    result = dict(through_progress=through_progress, checkpoints=checkpoints, n=len(episodes),
                  seconds=run["seconds"], decisions_s=run["decisions_s"],
                  episodes_s=len(episodes)/run["seconds"], errors=run["errors"],
                  disconnect_delta=max(disconnects)-min(disconnects),
                  reset=summary([r["reset"] for r in episodes]),
                  step=summary([v for r in episodes for v in r["steps"]]),
                  matched=sum("mark" in r for r in episodes),
                  cpu=median(r["game_cpu_pct"] for r in resources),
                  ranges={k: [min(values), max(values)] for k in ("game_rss", "game_private", "python_rss")
                          if (values := [r[k] for r in resources])},
                  counters={k: [min(values), max(values)] for k in episodes[0]
                            if k not in ("steps", "mark") and (values := [r[k] for r in episodes])},
                  first=window(episodes[:50]), last=window(episodes[-50:]),
                  windows=[window(episodes[i:i+50]) for i in range(0, len(episodes), 50)])
    (path/"trend.json").write_text(json.dumps(result, indent=2)+"\n")
    print(path, result["n"], "resets", result["matched"], "matched", result["decisions_s"], "decisions/s")
    for key in ("first", "last"):
        print(key, {k: round(v, 3) if v is not None else v for k, v in result[key].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--through-progress", action="store_true",
                        help="Only include episodes through the last verified soak progress line")
    args = parser.parse_args()
    for folder in args.paths:
        analyze(folder, args.through_progress)
