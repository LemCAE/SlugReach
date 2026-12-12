"""Held-out directed C6 probes on uncut vanilla arena imports."""
from hashlib import sha256
import json
from pathlib import Path

from environments.generators.room import _png

ROOT = Path(__file__).resolve().parents[2]
WORLD = ROOT / "outputs/game/RainWorld_Data/StreamingAssets/world"

# Native lower-left coordinates. Spawn is the arena placement cell, goal is a head tile.
PROBES = (
    ("valid", "HI_A11", "flat", (7, 20), (15, 21), {}),
    ("test", "SU_A29", "flat", (9, 26), (21, 27), {}),
    ("test", "SU_A10", "rise", (9, 19), (19, 22), {"edge": 16}),
    ("test", "SU_A40", "gap", (32, 18), (41, 19), {"edge": 36}),
    ("test", "SU_A02", "vertical", (28, 16), (28, 21), {}),
    ("test", "HI_A14", "horizontal", (31, 8), (34, 12), {"beam_x": 31}),
    ("test", "SU_A03", "platform", (34, 10), (36, 15), {"beam_x": 36}),
    ("test", "SU_A28", "narrow", (28, 5), (35, 5), {}),
    ("test", "HI_A16", "wall", (18, 12), (18, 21), {}),
    ("test", "SU_A04", "shortcut", (34, 9), (31, 7), {"pipe": [[37, 9], [32, 7]]}),
    ("test", "GW_A10", "water", (20, 16), (29, 17), {}),
    ("test", "SS_A11", "zero", (23, 8), (23, 16), {"gravity": 0.0}),
    ("test", "SU_A07", "combo", (16, 8), (21, 15), {"beam_x": 21}),
)


def _read(source, spawn, goal):
    path = WORLD / (source[:2].lower() + "-rooms") / (source.lower() + ".txt")
    raw = path.read_bytes()
    lines = raw.decode("utf-8-sig").splitlines()
    if lines[0].upper() != source or "|" in lines[3]:
        raise ValueError(f"Expected original single-camera room {source}")
    dimensions, water, _ = lines[1].split("|")
    w, h = map(int, dimensions.split("*"))
    tiles = lines[11].rstrip("|").split("|")
    if len(tiles) != w*h:
        raise ValueError(f"Malformed terrain in {source}")
    for x, y in (spawn, goal):
        if not (0 < x < w-1 and 0 < y < h-1 and tiles[x*h+h-1-y].split(",")[0] in ("0", "3")):
            raise ValueError(f"Blocked or invalid endpoint {source} {(x, y)}")
    # Ignore room name, water, camera, baked data and ordering of flags for deduplication.
    cells = []
    for tile in tiles:
        kind, *flags = map(int, tile.split(","))
        cells.append([kind, *sorted(set(flags))])
    geometry = json.dumps([w, h, cells], separators=(",", ":")).encode()
    return lines, dict(source=source, source_sha256=sha256(raw).hexdigest(),
                       terrain_sha256=sha256(geometry).hexdigest(), water_tile=int(water))


def cases(directory: Path, split="test"):
    """Use only the private game copy. Check both splits before writing any rooms."""
    if split not in {"test", "valid"}:
        raise ValueError("C6 probes are reserved for valid/test")
    directory = Path(directory).resolve()
    if not directory.is_relative_to((ROOT / "outputs").resolve()) or directory.is_relative_to(WORLD):
        raise ValueError("Arena imports must stay in outputs outside the source rooms")
    selected = []
    seen = set()
    for i, (group, source, skill, spawn, goal, params) in enumerate(PROBES):
        lines, origin = _read(source, spawn, goal)
        if origin["terrain_sha256"] in seen:
            raise ValueError(f"Duplicate C6 terrain {source}")
        seen.add(origin["terrain_sha256"])
        if group != split:
            continue
        lines[0] = f"LAB_C6_{source}"
        task = dict(room=lines[0], spawn=list(spawn), goal=list(goal), skill=skill,
                    seed=62000+i, limit=70, split=split, gravity=1., **origin)
        task.update(params)
        selected.append((task, lines))

    directory.mkdir(parents=True, exist_ok=True)
    image = _png()
    for task, lines in selected:
        room = directory / task["room"]
        room.with_suffix(".txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
        room.with_name(room.name+"_1.png").write_bytes(image)
        x, y = task["spawn"]
        meta = dict(schema=1, layout="vanilla", spawn_x=x, spawn_y=y, gravity=task["gravity"])
        room.with_suffix(".json").write_text(json.dumps(meta)+"\n", encoding="utf-8")
    return [task for task, _ in selected]


def _head(state):
    pos = state["chunks"][0]["position"]
    return pos["x"]/20, pos["y"]/20


def success(case, state, history):
    if state["dead"] or state["shortcut"] or state["room"] != case["room"]:
        return False
    x, y = _head(state)
    return [int(x//1), int(y//1)] == case["goal"]


def teacher(case, state, history):
    """Skill-informed rule controller. All motion uses the same input interface as BC."""
    x, y = _head(state)
    gx, gy = case["goal"]
    skill = case["skill"]
    t = len(history)

    def steer(target, pos):
        return 1 if pos < target+.22 else -1 if pos >= target+.78 else 0

    dx, dy, jump = steer(gx, x), 0, False
    if skill in ("flat", "gap", "rise") and t < 3:
        dy = 1
    elif skill == "narrow":
        dy = -1
    elif skill == "shortcut":
        if state["shortcut"]:
            return {}
        exited = any(s["shortcut"] for s, _ in history)
        dx = -1 if exited else 1
        dy = -1 if not exited and x < case["pipe"][0][0]-.7 else 0
    elif skill in ("vertical", "horizontal", "combo", "platform"):
        beam = case.get("beam_x", gx)
        dx = steer(beam, x)
        if abs(beam+.5-x) < .85 or "Beam" in state["animation"]:
            dy = 1
            if y >= gy and skill == "horizontal":
                dx, dy = steer(gx, x), 0
    elif skill == "water":
        dy = steer(gy, y)
    elif skill == "zero":
        dy, jump = steer(gy, y), t % 12 == 0
    elif skill == "wall":
        dx = 1 if t % 10 < 5 else -1
        if state["can_wall_jump"]:
            dx = 1 if state["can_wall_jump"] > 0 else -1
        jump = (state["can_jump"] > 0 or state["can_wall_jump"] != 0) and (
            not history or not history[-1][1].get("jump"))
    elif "edge" in case:
        previous = [i for i, (_, a) in enumerate(history) if a.get("jump")]
        if not previous:
            jump = x >= case["edge"]-1 and state["can_jump"] > 0
        else:
            jump = t-previous[0] < 4
    return dict(x=dx, y=dy, jump=jump)


def _native_hash(lines):
    """Independent prediction of Mod ReadTerrain from the installed vanilla text."""
    width, height = map(int, lines[1].split("|")[0].split("*"))
    tiles = lines[11].rstrip("|").split("|")
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    codes = []
    for y in range(height):
        for x in range(width):
            kind, *flags = map(int, tiles[x*height+height-1-y].split(","))
            pipe = bool({3, 4, 5, 9, 12}.intersection(flags))
            codes.append(alphabet[kind | (8*(1 in flags)) | (16*(2 in flags)) | (32*pipe)])
    terrain = dict(width=width, height=height, tiles="".join(codes))
    return sha256(json.dumps(terrain, sort_keys=True).encode()).hexdigest()


def audit(trace):
    """Recheck C6 provenance and the first goal hit against per-tick observations."""
    case = trace["case"]
    lines, origin = _read(case["source"], case["spawn"], case["goal"])
    if any(case[k] != v for k, v in origin.items()) or _native_hash(lines) != trace["terrain"]:
        raise ValueError("Native terrain or source mismatch")
    initial = trace["initial"]
    if (initial["room"] != case["room"] or initial["gravity"] != case["gravity"]
            or initial["has_water"] != (case["water_tile"] >= 0) or initial["character"] != "White"):
        raise ValueError("Native reset conditions mismatch")
    hit = None
    tick = 0
    for step in trace["steps"]:
        for state in step["frames"]:
            tick += 1
            if state is None and trace["end"] == "player_missing" and tick == trace["frames"]:
                break
            if (state["tick"] != tick or state["game_clock"] != initial["game_clock"] + tick
                    or state["requested"] != step["action"] or state["room"] != case["room"]):
                raise ValueError("Native timing, input or room mismatch")
            if step["decision"] >= 0 and hit is None and success(case, state, []):
                hit = tick
    expected = "REACHABLE" if hit is not None else "UNKNOWN"
    if (tick != trace["frames"] or expected != trace["status"]
            or hit != trace["success_tick"] or (hit is not None) != trace["success"]):
        raise ValueError("Inconsistent evidence for target")
    return expected


if __name__ == "__main__":
    import argparse
    from .native import read

    parser = argparse.ArgumentParser(description="Audit archived C6 native trials")
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    paths = sorted(directory.rglob("*.json.gz"))
    if not paths:
        parser.error("No .json.gz traces")
    for path in paths:
        print(path, audit(read(path)))
