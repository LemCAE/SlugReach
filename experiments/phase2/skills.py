"""Survivor native motor probes. Coordinates in tiles, bottom left origin."""
from pathlib import Path

from environments.generators.room import generate

SKILLS = tuple("walk turn crawl jump gap ledge drop pounce pole descend beam transfer "
               "wall tunnel shaft pipe combo flip slide roll swim dive low zero throw "
               "beamgap cross surface shore bend".split())
LEVELS = {"train": (0, 1, 2, 3), "valid": (4,), "test": (5,), "stress": (6,)}


def cases(directory: Path, split: str):
    tasks = [_build(directory, skill, i) for skill in SKILLS
             for i in LEVELS["stress" if split == "clean" else split]]
    if split == "clean":
        for task in tasks:
            task["prefix"].pop()
    return tasks


def _build(directory, skill, i, *, geometry=None, name=None, gravity=None, pole_height=15):
    edge, distance, width = geometry or (17+i, (5, 7, 4, 6, 5, 8, 6)[i], (2, 3, 4, 5, 3, 4, 3)[i])
    start = [edge-distance, 4]
    goal = [edge+width+2, 5]
    room = name or f"LAB_S2_{skill.upper()}_{i}"
    case = dict(skill=skill, room=room, spawn=start, goal=goal, seed=731+i,
                limit=65, edge=edge, width=width)
    if gravity is None:
        gravity = {"low": .45, "zero": 0}.get(skill, 1)
    path = generate(directory, room, "flat", gravity=gravity)
    lines = path.read_text(encoding="ascii").splitlines()
    cells = lines[11].split("|")

    def fill(x, y, w, h, kind="1"):
        for col in range(x, x+w):
            for row in range(y, y+h):
                cells[col*38 + 37-row] = kind

    if skill == "turn":
        start[0], goal[0] = goal[0], start[0]
        case["prefix"] = [[{"x": 1, "y": 1}, 14]]
    elif skill == "crawl":
        goal[:] = [edge+1, 4]
    elif skill == "jump":
        goal[:] = [start[0], 7]
    elif skill in ("gap", "low", "combo", "throw", "pounce"):
        if skill == "pounce":
            start[0] = edge-3
            width += 2
            goal[0] = edge+width+1
        if skill == "throw":
            case["items"] = ["rock"]
        fill(edge, 1, width, 3, "0")
        if skill == "combo":
            fill(goal[0]+2, 4, 1, 12, "0,1")
            goal[:] = [goal[0]+2, 10]
            case["limit"] = 90
    elif skill == "ledge":
        rise = 2 + i % 2
        fill(edge, 4, 14, rise)
        goal[:] = [edge+2, 5+rise]
    elif skill in ("drop", "roll"):
        height = width + (17 if skill == "roll" else 2)
        fill(1, 4, edge-1, height)
        start[1] += height
        goal[0] = edge + (6 if skill == "roll" else 3)
    elif skill in ("pole", "descend", "transfer"):
        fill(edge, 4, 1, pole_height, "0,1")
        goal[:] = [edge, 9+width]
        if skill == "descend":
            start[0] = edge
            case["prefix"] = [[{"y": 1}, 72+width]]
            goal[1] = 7
        if skill == "transfer":
            fill(edge+width, 4, 1, pole_height, "0,1")
            goal[0] += width
            case["limit"] = 90
    elif skill == "beam":
        fill(start[0]-2, 6, 21, 1, "0,2")
        goal[:] = [edge+1, 6]
    elif skill == "beamgap":
        case["limit"] = 95
        fill(start[0]-2, 6, distance+2, 1, "0,2")
        fill(edge+width, 6, 7, 1, "0,2")
        goal[:] = [edge+width+1, 6]
    elif skill == "cross":
        case["limit"] = 95
        fill(start[0]-2, 6, distance+2, 1, "0,2")
        fill(edge, 4, 1, 14, "0,1")
        goal[:] = [edge, 10]
    elif skill == "wall":
        width = 3 + i % 3
        fill(edge-1, 4, 1, 18)
        fill(edge+width, 4, 1, 18)
        start[0] = edge+1
        goal[:] = [edge+width//2, 11]
    elif skill in ("tunnel", "bend"):
        fill(edge, 5, width+1, 3)
        goal[1] = 4
        if skill == "bend":
            fill(edge, 5, width+1, 9)
            fill(edge+width+2, 4, 2, 10)
            goal[:] = [edge+width+1, 9]
            case["limit"] = 100
    elif skill == "shaft":
        fill(edge-3, 4, 3, 10+width)
        fill(edge+1, 4, 3, 10+width)
        start[0] = edge
        goal[:] = [edge, 8+width]
    elif skill == "pipe":
        exit_x = edge+7+width
        fill(edge, 2, exit_x-edge+1, 1, "1,3")
        for x in (edge, exit_x):
            fill(x, 3, 1, 1, "4,3")
        fill(edge+3, 4, 2, 33)
        goal[:] = [exit_x+2, 5]
        case["limit"] = 95
    elif skill in ("flip", "slide"):
        goal[:] = [edge-1, 7] if skill == "flip" else [edge+1, 4]
    elif skill in ("swim", "dive", "surface", "shore"):
        lines[1] = f"64*38|{9+width}|0"
        start[1] = 9+width
        goal[:] = [edge, 10+width] if skill == "swim" else [start[0], 6]
        if skill == "surface":
            start[1] = 5
            case["prefix"] = [[{"y": -1}, 14]]
            goal[:] = [start[0], 10+width]
        if skill == "shore":
            fill(edge, 4, 10, 6+width)
            goal[:] = [edge+2, 11+width]
    elif skill == "zero":
        start[1], goal[1] = 5, 5
        fill(start[0], 4, 1, 5, "0,1")
    if i == 6:
        case.setdefault("prefix", []).append([{"x": -1, "y": -1}, 5])
    lines[11] = "|".join(cells)
    path.write_text("\n".join(lines)+"\n", encoding="ascii")
    return case


def head(state):
    p = state["chunks"][0]["position"]
    return p["x"]/20, p["y"]/20


def action(x=0, y=0, jump=False):
    return dict(x=x, y=y, jump=bool(jump))


def teacher(case, state, history):
    skill, edge = case["skill"], case["edge"]
    x, y = head(state)
    vx = state["chunks"][0]["velocity"]["x"]
    gx, gy = case["goal"]
    dx = gx+.5-x
    d = 1 if dx > .25 else -1 if dx < -.25 else 0
    n = len(history)
    anim = state["animation"]
    beam = "Beam" in anim
    since = next((i for i, (_, a) in enumerate(reversed(history), 1) if a.get("jump")), 999)
    if skill in ("walk", "turn"):
        return action(0 if abs(dx-vx*.12) < .6 else d, 1)
    if skill == "crawl":
        return action(d, -1)
    if skill in ("tunnel", "bend"):
        if skill == "bend" and x >= gx+.15:
            return action(y=1, jump=n % 7 == 3)
        return action(d)
    if skill == "jump":
        return action(y=1, jump=6 <= n % 20 < 11)
    if skill == "pounce":
        if any(s["charge"] >= 20 for s, _ in history) or state["charge"] >= 20:
            return action(d)
        if state["body_mode"] != "Crawl" or n < 4:
            return action(1 if n < 3 else 0, -1)
        return action(jump=True)
    if skill in ("pole", "combo", "transfer", "descend") and (skill != "combo" or x > gx-2):
        if skill == "descend":
            return action(0, -1) if beam else action(d, 1)
        if skill == "transfer" and beam and x < edge+1 and y >= gy-1:
            return action(1, 0, since > 3)
        target = edge if skill == "transfer" and x < edge+1 and since == 999 else gx
        return action(0 if beam or abs(target+.5-x) < .35 else (1 if target+.5 > x else -1), 1)
    if skill in ("beamgap", "cross"):
        if skill == "cross" and x >= edge-.3:
            return action(d, 1)
        if skill == "beamgap" and x >= edge-1:
            if anim == "HangFromBeam" and x < edge:
                return action(y=1)
            if anim == "StandOnBeam" and x < edge:
                return action(1, jump=x >= edge-.55)
            if not beam and since == 1 and sum(a["jump"] for _, a in history[-4:]) < 4:
                return action(d, 1, True)
        if x >= edge-1 and not beam:
            return action(d, 1)
    if skill in ("beam", "cross", "beamgap"):
        return action(d if beam else 0, 0 if beam else 1, not beam and n % 16 < 4)
    if skill == "wall":
        if n < 6:
            return action(y=1)
        if n < 9:
            return action(1, jump=True)
        wall = state["can_wall_jump"]
        if wall and since > 2:
            return action(1 if wall > 0 else -1, jump=True)
        return action(history[-1][1]["x"] if history else 1, jump=not n)
    if skill == "shaft":
        return action(y=1, jump=n % 7 == 3)
    if skill == "pipe":
        if state["shortcut"]:
            return action()
        if x < edge+5:
            diff = edge+.5-x
            return action(0 if abs(diff-vx*.08) < .32 else (1 if diff > 0 else -1),
                          -1 if abs(diff) < 1.3 else 0)
        return action(d)
    if skill == "flip":
        if x < edge and not any(head(s)[0] >= edge for s, _ in history):
            return action(1, 1)
        return action(-1, jump=history[-1][1]["x"] == -1)
    if skill == "slide":
        return action(1, -1 if x >= edge-1 else 1, x >= edge-1)
    if skill == "roll":
        return action(1, -1 if x > edge+.5 else 1)
    if skill == "swim":
        return action(d, 1 if y < gy else 0)
    if skill == "dive":
        return action(y=-1)
    if skill == "surface":
        return action(d if abs(dx) > .65 else 0, 1)
    if skill == "shore":
        return action(d, 1, x > edge-1.5 and n % 8 < 3)
    if skill == "zero":
        return action(d, 0, n % 10 == 2)
    if skill == "drop":
        return action(d)
    offset = case.get("offset", .85)
    jump = edge-offset <= x < edge+case["width"] and since > 6 and state["can_jump"] > 0
    hold = since == 1 and not (len(history) >= 4 and all(a.get("jump") for _, a in history[-4:]))
    a = action(d, jump=jump or hold)
    if skill == "throw" and hold:
        a["throw_item"] = True
    return a


def success(case, state, history):
    if state["dead"] or state["shortcut"]:
        return False
    x, y = head(state)
    gx, gy = case["goal"]
    skill = case["skill"]
    if skill == "wall":
        near = abs(x-gx-.5) <= 2.6 and y >= gy
    elif skill == "roll":
        near = gx-4 <= x <= gx+5 and y <= 6
    else:
        near = abs(x-gx-.5) <= 1.15 and abs(y-gy-.5) <= 1.35
    if not near:
        return False
    states = [s for s, _ in history] + [state]
    modes = {s["body_mode"] for s in states}
    animations = {s["animation"] for s in states}
    if skill in ("turn", "walk"):
        return "Stand" in modes and abs(state["chunks"][0]["velocity"]["x"]) < 2.5
    if skill == "jump":
        return y >= 6.7
    if skill in ("gap", "ledge", "low", "drop", "throw", "pounce"):
        if not any(c["contact_y"] == -1 for c in state["chunks"]):
            return False
        if skill == "throw":
            return not any(state["held"]) and any(a.get("throw_item") and any(s["held"]) for s, a in history)
        if skill == "pounce":
            return any(s["charge"] >= 20 for s in states)
        return True
    if skill in ("pole", "descend", "transfer", "combo", "cross"):
        if skill == "combo" and not any(a["jump"] and head(s)[0] <= case["edge"] and s["can_jump"] > 0 for s, a in history):
            return False
        if skill == "cross" and "HangFromBeam" not in animations:
            return False
        if skill == "descend" and head(states[0])[1] < y+2:
            return False
        if skill == "transfer" and not any(s["animation"] == "ClimbOnBeam" and head(s)[0] < case["edge"]+1 and a["jump"] for s, a in history):
            return False
        return state["animation"] == "ClimbOnBeam"
    if skill in ("beam", "beamgap"):
        if skill == "beamgap" and not any(s["animation"] == "StandOnBeam" and head(s)[0] < case["edge"] and a["jump"] for s, a in history):
            return False
        return state["animation"] in ("HangFromBeam", "StandOnBeam")
    if skill == "wall":
        return any(s["can_wall_jump"] for s in states)
    if skill == "pipe":
        return any(s["shortcut"] for s in states)
    if skill == "shore":
        return "Swimming" in modes and state["body_mode"] != "Swimming" and any(c["contact_y"] == -1 for c in state["chunks"])
    if skill == "surface":
        return "DeepSwim" in animations and state["animation"] == "SurfaceSwim"
    if skill in ("swim", "dive"):
        return state["has_water"] and "Swimming" in modes
    if skill in ("tunnel", "shaft", "bend"):
        return "CorridorClimb" in modes
    if skill == "crawl":
        return "Crawl" in modes
    if skill in ("slide", "flip", "roll"):
        return {"slide": "BellySlide", "flip": "Flip", "roll": "Roll"}[skill] in animations
    if skill == "zero":
        return state["gravity"] == 0
    raise KeyError(skill)
