"""Arena adapter for the existing D0–D9 solvers. Arrays use bottom-up [y, x]."""
import json
from pathlib import Path

import numpy as np

from experiments.potential_field.maps import classify_shortcuts
from experiments.potential_field.model import DIRECTIONS, Options, generate


def _pairs(indices, palette):
    # Reconstruct traces only for simple, isolated, internally marked normal pipes.
    normal = np.array([3 in tile[1:] for tile in palette])[indices]
    mouths = np.array([tile[0] == 4 for tile in palette])[indices] & normal
    cells = {tuple(p) for p in np.argwhere(normal)[:, ::-1].tolist()}
    starts = {tuple(p) for p in np.argwhere(mouths)[:, ::-1].tolist()}
    traces = []
    for start in sorted(starts):
        path = [start]
        seen = {start}
        while True:
            x, y = path[-1]
            candidates = ({(x+dx, y+dy) for dx, dy in DIRECTIONS.values()} & cells) - seen
            if len(candidates) != 1:
                break
            end = candidates.pop()
            path.append(end)
            if end in starts:
                traces.append(dict(kind="normal", start=start, end=end, path=path))
                break
            seen.add(end)
    links, _ = classify_shortcuts(indices, palette, traces, ())
    return [link["endpoints"] for link in links]


def grid(room_path):
    """Read an arena .txt plus its .json sidecar. Never infer cross-room links."""
    path = Path(room_path).with_suffix(".txt")
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    width, height = map(int, lines[1].split("|")[0].split("*"))
    codes = lines[11].rstrip("|").split("|")
    ids = {code: i for i, code in enumerate(dict.fromkeys(codes))}
    palette = [tuple(map(int, code.split(","))) for code in ids]
    indices = np.array([ids[code] for code in codes]).reshape(width, height).T[::-1]
    kind = np.array([t[0] for t in palette])[indices]
    v = np.array([1 in t[1:] for t in palette])[indices]
    h = np.array([2 in t[1:] for t in palette])[indices]
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8-sig"))
    return kind, v, h, _pairs(indices, palette), float(meta["gravity"])


def field(grid_tuple, goal_xy, version: int):
    """Return raw [0,1] potentials with zero at masked cells, 1 at the goal."""
    kind, v, h, pairs, gravity = grid_tuple
    goal = tuple(int(i) if isinstance(i, np.integer) else i for i in goal_xy)
    result = generate(kind, v, h, goal, gravity, Options(f"D{version}"), shortcuts=pairs)
    return np.nan_to_num(result.potential)


def directed_field(grid_tuple, goal_xy, confirmed_arcs):
    """D9 plus optional, explicitly confirmed, one-way intra-room transports.

    A local leg to mouth a scores F_a(x). A route via a→b scores F_a(x) V(b).
    Max over alternatives, including direct travel. All factors are in [0,1],
    so removing a repeated arc cannot hurt and N passes suffice for N arcs.
    """
    arcs = {(tuple(a), tuple(b)) for a, b in confirmed_arcs if tuple(a) != tuple(b)}
    kind = grid_tuple[0]
    height, width = kind.shape
    for arc in arcs:
        for x, y in arc:
            if not (0 <= x < width and 0 <= y < height and kind[y, x] == 4):
                raise ValueError("单向管道两端必须是房内管口格")
    value = field(grid_tuple, goal_xy, 9)
    approach = {a: field(grid_tuple, a, 9) for a in sorted({a for a, _ in arcs})}
    for _ in arcs:
        previous = value.copy()
        for a, (x, y) in arcs:
            np.maximum(value, approach[a] * previous[y, x], out=value)
        if np.array_equal(value, previous):
            break
    return value
