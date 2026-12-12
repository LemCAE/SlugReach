"""One directed record per original arena probe. Keep original and replay outcomes distinct."""

import json
from collections import defaultdict

from .comparison import room_rows
from .core import ROOT, read, real


def export():
    records = []
    for split in ("regression", "valid", "test"):
        grouped = defaultdict(list)
        for row in room_rows(split):
            grouped[row["source"]].append(row)
        for source, rows in sorted(grouped.items()):
            attempts = {}
            outcomes = {}
            for row in rows:
                path = ROOT / row["file"]
                d = read(path)
                real.audit(d)
                c = d["case"]
                key = row["file"]
                outcomes[row["method"]] = dict(
                    status=d["status"],
                    attempts=1 + row["retries"],
                    last=key,
                    first_decisions=row["first"],
                    budget_used=row["decisions"],
                )
                if key not in attempts:
                    state = d["steps"][0]["frames"][-1]
                    info = dict(
                        initial=d["initial"],
                        start=state,
                        native_sha256=d["terrain"],
                        environment_sha256=d["environment"],
                        status=d["status"],
                        hit_tick=d["success_tick"],
                        game=d["game"],
                        mode=d["mode"],
                    )
                    if d["success"]:
                        replay = (
                            path.parent.with_name(path.parent.name.replace("rooms-", "recheck-"))
                            / path.name
                        )
                        info.update(
                            replay=replay.relative_to(ROOT).as_posix(),
                            exact=row["exact"],
                            hit_again=row["replay"],
                            sha256=read(replay)["origin"],
                        )
                    attempts[key] = info
            found = any(row["success"] for row in rows)
            records.append(
                dict(
                    schema="arena-head-v1",
                    split=split,
                    case=c,
                    source=source,
                    task="exit_adjacent" if c.get("mouths") else "tile",
                    status="REACHABLE" if found else "UNKNOWN",
                    reproduced=any(r["replay"] for r in rows),
                    exact=any(r["exact"] for r in rows),
                    arena=True,
                    story_exit_verified=False,
                    methods=outcomes,
                    final_attempts=attempts,
                )
            )
    if len({r["source"] for r in records}) != 92:
        raise ValueError("Expected 12 regression and 80 new sources")
    (ROOT / "reachability.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    print(len(records), sum(r["reproduced"] for r in records))


if __name__ == "__main__":
    export()
