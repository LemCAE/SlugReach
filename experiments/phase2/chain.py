"""C4/C5: cross a gap, catch a vertical beam, climb, leap to a second beam."""
import sys
from environments.generators.room import generate
from . import skills
from .learn import controller, layout, load
from .native import ROOMS, batch, head


def tasks():
    for i, (gap, spacing, approach) in enumerate(((2, 3, 4), (3, 2, 7), (4, 4, 5),
                                                  (3, 5, 6), (5, 3, 8), (4, 2, 9))):
        edge = 19+i
        room = f"LAB_CHAIN_{i}"
        first = edge+gap+4
        target = first+spacing
        path = generate(ROOMS, room, "gap", gap=gap, rise=0, feature_x=edge)
        lines = path.read_text().splitlines()
        cells = lines[11].split("|")
        for x in (first, target):
            for y in range(4, 20):
                cells[38*x+37-y] = "0,1"
        lines[11] = "|".join(cells)
        path.write_text("\n".join(lines)+"\n")
        yield dict(skill="chain", room=room, seed=4210+i, spawn=[edge-approach, 4],
                   goal=[target, 12], limit=135)


def geometry(case):
    kind, v, *_ = layout(case["room"])
    start = case["spawn"][0]
    gx = case["goal"][0]
    edge = next(x for x in range(start, gx) if kind[3, x] == 0)
    first = next(x for x in range(edge, gx) if v[8, x])
    width = next(x for x in range(edge, first) if kind[3, x] == 1)-edge
    return edge, first, width


def success(case, state, history):
    edge, first, _ = geometry(case)
    gx, gy = case["goal"]
    x, y = head(state)
    if state["animation"] != "ClimbOnBeam" or abs(x-gx-.5) > .65 or abs(y-gy-.5) > 1.35:
        return False
    launched = False
    for s, a in history:
        sx, sy = head(s)
        if sx <= edge and a["jump"] and s["can_jump"] > 0:
            launched = True
        if (launched and s["animation"] == "ClimbOnBeam" and abs(sx-first-.5) < .65
                and sy > 8 and a["jump"]):
            return True
    return False


def policy(case, mode, net, arm):
    edge, first, width = geometry(case)
    approach = dict(case, skill="combo", edge=edge, width=width, goal=[first, 10])
    transfer = dict(case, skill="transfer", edge=first, width=case["goal"][0]-first)
    stages = [approach, transfer]
    controls = [controller(net, arm, c) for c in stages]
    switch = None

    def act(c, s, history):
        nonlocal switch
        x, y = head(s)
        if switch is None and s["animation"] == "ClimbOnBeam" and abs(x-first-.5) < .65 and y >= 8:
            switch = len(history)
        leg = int(switch is not None)
        control = skills.teacher if mode == "expert" or (mode == "mixed" and leg) else controls[leg]
        return control(stages[leg], s, history[switch or 0:])
    return act


def evaluate(modes):
    for mode in modes:
        net, meta = load("local11" if mode in ("mixed", "expert") else mode)
        batch("chain-"+mode, list(tasks()), sys.modules[__name__],
              lambda c: policy(c, mode, net, meta["arm"]))


if __name__ == "__main__":
    evaluate(("expert", "local11", "timed11", "mixed"))
