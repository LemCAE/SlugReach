"""Freeze uncut single-camera arena probes independently of controller outcomes."""

import json
import math
import random
import re
from itertools import permutations

from environments.generators.room import _png

from .core import ROOMS, ROOT, real


def endpoints(lines):
    w, h = map(int, lines[1].split("|")[0].split("*"))
    cells = [tuple(map(int, t.split(","))) for t in lines[11].rstrip("|").split("|")]
    if len(cells) != w * h:
        return [], []
    grid = {(x, y): cells[x * h + h - 1 - y] for x in range(w) for y in range(h)}

    def around(point):
        x, y = point
        return [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]

    def free(p):
        x, y = p
        return 1 < x < w - 2 and 1 < y < h - 2 and grid[p][0] in (0, 3)

    doors = []
    for point, tile in grid.items():
        if 4 not in tile[1:]:
            continue
        seen = {point}
        while grid[point][0] != 4:
            options = [q for q in around(point) if q not in seen and 3 in grid.get(q, ())[1:]]
            if len(options) != 1:
                break
            point = options[0]
            seen.add(point)
        if grid[point][0] == 4:
            open_cells = [q for q in around(point) if free(q)]
            if len(open_cells) == 1:
                doors.append((point, open_cells[0]))
    water = int(lines[1].split("|")[1])
    local = []
    for (x, y), t in grid.items():
        if not free((x, y)) or not free((x, y + 1)):
            continue
        if y == water:
            local.append(((x, y), "water"))
        elif 1 in t[1:] or 2 in t[1:]:
            local.append(((x, y), "pole"))
        elif grid[x, y - 1][0] in (1, 3):
            local.append(((x, y), "ground"))
    return doors, local


def candidates():
    rng = random.Random(317201)
    excluded = {p[1] for p in real.PROBES}
    files = sorted(real.WORLD.glob("*-rooms/*.txt"))
    rng.shuffle(files)
    for path in files:
        source = path.stem.upper()
        if source in excluded or not re.fullmatch("[A-Z]{2}_[A-Z][0-9]+", source):
            continue
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        if (
            len(lines) < 12
            or len(lines[1].split("|")) != 3
            or lines[0].upper() != source
            or "|" in lines[3]
        ):
            continue
        doors, local = endpoints(lines)
        exits = [
            (a, b, dict(mouths=[u, v]))
            for (u, a), (v, b) in permutations(doors, 2)
            if 6 <= math.dist(a, b) <= 40
        ]
        if exits:
            yield "exit", source, rng.choice(exits)
        rng.shuffle(local)
        for tag in ("water", "pole", "ground"):
            options = [
                (a, b, {})
                for a, t in local[:80]
                for b, k in local[:80]
                if k == tag
                and (t == "ground" or t == k)
                and 7 <= math.dist(a, b) <= 15
                and (tag != "water" or t == "water")
            ]
            if options:
                yield tag, source, rng.choice(options)


def freeze():
    path = ROOT / "rooms.json"
    if not path.exists():
        seen = set()
        pool = list(candidates())
        records = []
        for split, n in (("valid", 1), ("test", 3)):
            for tag, count in (("water", 2), ("exit", 10), ("pole", 4), ("ground", 4)):
                left = n * count
                for kind, source, (spawn, goal, extras) in pool:
                    if source in seen or kind != tag:
                        continue
                    _, origin = real._read(source, spawn, goal)
                    if origin["terrain_sha256"] in seen:
                        continue
                    seen.update((source, origin["terrain_sha256"]))
                    records.append(
                        dict(
                            skill=tag,
                            spawn=spawn,
                            goal=goal,
                            split=split,
                            seed=77000 + len(records),
                            limit=100,
                            soft=50,
                            gravity=0.0 if source.startswith("SS_") else 1.0,
                            room="LAB_P3R_" + source,
                            **extras,
                            **origin,
                        )
                    )
                    left -= 1
                    if not left:
                        break
                if left:
                    raise ValueError((tag, left))
        path.write_text(json.dumps(records, indent=2))
    tasks = json.loads(path.read_text())
    image = _png()
    for c in tasks:
        lines, origin = real._read(c["source"], c["spawn"], c["goal"])
        if any(c[k] != v for k, v in origin.items()):
            raise ValueError(c["source"])
        lines[0] = c["room"]
        room = ROOMS / c["room"]
        file = room.with_suffix(".txt")
        if not file.exists():
            file.write_text("\n".join(lines) + "\n")
        else:
            # Loading another split must not rewrite rooms in use by a simulator.
            current = file.read_text().splitlines()
            if current[:2] != lines[:2] or current[11] != lines[11]:
                raise ValueError(f"Room geometry changed: {file}")
        png = room.with_name(room.name + "_1.png")
        if not png.exists():
            png.write_bytes(image)
        x, y = c["spawn"]
        meta = dict(schema=1, layout="vanilla", spawn_x=x, spawn_y=y, gravity=c["gravity"])
        sidecar = room.with_suffix(".json")
        if not sidecar.exists():
            sidecar.write_text(json.dumps(meta))
        elif json.loads(sidecar.read_text()) != meta:
            raise ValueError(f"Changed arena settings: {sidecar}")
    return tasks


if __name__ == "__main__":
    print(len(freeze()))
