"""Geometry feasibility probe only. Every trial gets a fresh native game."""
import math
from pathlib import Path

from environments.generators.room import generate
from tools.p01 import relative_clock, summary


def build(directory, count):
    """Repeat sealed copies of the generated flat and gap rooms, retaining one den."""
    if count not in (2, 4):
        raise ValueError("Expected two or four cells")
    name = f"LAB_P02_{count}"
    path = generate(directory, name, "flat")
    lines = path.read_text().splitlines()
    lines[1] = f"{64*count}*38|-1|0"
    lines[3] = "|".join(f"{1280*i},0" for i in range(count))
    image = path.with_name(name + "_1.png").read_bytes()
    for camera in range(2, count+1):
        path.with_name(f"{name}_{camera}.png").write_bytes(image)
    tiles = []
    for index in range(count):
        kind = "gap" if index % 2 else "flat"
        src = generate(directory, f"LAB_P02_{kind.upper()}", kind)
        cell = src.read_text().splitlines()[11].split("|")[:-1]
        if index:
            cell[3] = cell[38+3] = "1"
        tiles.extend(cell)
    lines[11] = "|".join(tiles) + "|"
    path.write_text("\n".join(lines)+"\n", encoding="ascii")
    return name


def local(frame, origin, offset):
    shifted = relative_clock(frame, origin)
    shifted.pop("room")
    shifted["chunks"] = [
        chunk | {"position": chunk["position"] | {"x": chunk["position"]["x"]-20*offset}}
        for chunk in frame["chunks"]]
    return shifted


def outcome(sequence, cells, dx, target_x):
    """Record first success without truncating the fixed action comparison."""
    from experiments.e00.environment import supported

    task = dict(target=(dx+target_x, 4.8), floor=3)
    previous = False
    for frame in sequence[1:]:
        ok = supported(frame, task, cells) and not frame["dead"]
        if ok and previous:
            return frame["tick"]
        previous = ok
    return None


def probe(bridge, live, args):
    import numpy as np
    from experiments.e00.environment import center, decode, layout_window

    root = Path("outputs/rooms")
    names = {count: build(root, count) for count in (2, 4)}
    references = {}
    results = {}
    for count in (1, 2, 4):
        bridge.phase = f"arena-{count}"
        live.phase(bridge.phase, "Hard reset geometry probe, alternating flat/gap")
        trials = []
        for n in range(24):
            index = n % count
            kind = "GAP" if n % 2 else "FLAT"
            name = names.get(count, "LAB_P02_" + kind)
            offset = 64*index
            bridge.load_room(name)
            state = bridge.reset(seed=42, spawn=(offset+25, 4))
            grid, _ = decode(bridge.terrain())
            assert grid.shape == (5, 38, count*64)
            frames = [state]
            for i in range(48):
                response = bridge.step({"x": int(i >= 10), "jump": 24 <= i < 29}, ticks=2)
                assert response["actual_ticks"] == 2 and response["termination"] == "tick_limit"
                frames.extend(response["frames"])
            trace = [local(f, state["game_clock"], offset) for f in frames]
            assert [f["game_clock"] for f in trace] == list(range(97))
            ref, terrain = references.setdefault(kind, (trace, grid))
            assert np.array_equal(grid[:, :30, offset:offset+64], terrain[:, :30])
            diffs = [i for i, (a, b) in enumerate(zip(ref, trace, strict=True)) if a != b]
            # Check the terrain mask at a wall too, even when the policy never visits it.
            edge_diff = [x for x in (1, 62) if not np.array_equal(
                layout_window(grid, offset+x, 4), layout_window(terrain, x, 4))]
            velocities = [i for i, (a, b) in enumerate(zip(ref, trace, strict=True))
                          if any(u["velocity"] != v["velocity"]
                                 for u, v in zip(a["chunks"], b["chunks"], strict=True))]
            goals = [dict(x=x, expected=outcome(ref, terrain, 0, x),
                          actual=outcome(frames, grid, offset, x)) for x in (28.5, 30.5)]
            windows = 0
            for f in frames:
                x, y = map(math.floor, center(f))
                assert offset < x < offset+63
                windows += not np.array_equal(layout_window(grid, x, y), layout_window(terrain, x-offset, y))
            first = diffs[0] if diffs else None
            detail = None if first is None else dict(tick=first, expected=ref[first], actual=trace[first])
            trials.append(dict(index=index, kind=kind, different=len(diffs), first=detail, windows=windows,
                               edge_diff=edge_diff, first_velocity=velocities[0] if velocities else None,
                               absolute_x=[[c["position"]["x"] for c in f["chunks"]] for f in frames],
                               goals=goals, trace=trace))
        rows = bridge.samples[bridge.phase]
        resets = [r["wall_ms"] for r in rows if r["op"] == "reset"]
        steps = [r for r in rows if r["op"] == "step"]
        results[count] = dict(reset=summary(resets[2:]), step=summary([r["wall_ms"] for r in steps]),
                              physics=summary([r["profile"]["physics_ms"] for r in steps]), trials=trials)
        live.emit("RESULT", f"cells={count} exact={sum(not t['different'] for t in trials)}/24 "
                  f"window mismatches={sum(t['windows'] for t in trials)}")
    return results
