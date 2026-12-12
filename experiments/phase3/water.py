"""Find submerged clearance from solid columns, without access to course labels."""

from experiments.phase2.explore import select, steer

from .core import ROOMS, batch, head, learn, real


def route(grid, state, goal):
    x, y = head(state)
    gx, gy = goal
    sign = 1 if gx > x else -1
    level = int(state["water_level"] / 20)
    columns = []
    for i in range(int(x), gx + sign, sign):
        bottom = level
        while bottom >= 1 and grid[bottom, i] == 1:
            bottom -= 1
        if bottom < level:
            columns.append((i, bottom))
    if not columns:
        return [goal]
    depth = max(1, min(b for _, b in columns) - 2)
    return [[int(x), depth], [columns[-1][0] + 2 * sign, depth], goal]


class Swim:
    def __init__(self, c, mode=3, model="local11", factory=None):
        self.c, self.mode = c, mode
        self.log = []
        self.stage = 0
        self.goals = None
        if factory is None and mode != 3:
            net, cp = learn.load(model)
            factory = lambda task: learn.controller(net, cp["arm"], task)
        self.factory = factory

    def __call__(self, c, s, h):
        x, y = head(s)
        if self.goals is None:
            if self.mode in (1, 2):
                self.goals = ([[26, 12]] if self.mode == 1 else [[20, 12], [28, 12]]) + [c["goal"]]
            else:
                self.goals = route(learn.layout(c["room"])[0], s, c["goal"])
            self.start = 0
            self.act = None
        gx, gy = self.goals[self.stage]
        if self.stage < len(self.goals) - 1 and (
            y <= gy + 1
            if self.stage == 0 and len(self.goals) > 2
            else abs(gx + 0.5 - x) < 0.85 and y < gy + 2
        ):
            self.stage += 1
            gx, gy = self.goals[self.stage]
            self.start = len(h)
            self.act = None
        skill = "dive" if self.stage == 0 and gy + 2 < y else "surface" if gy > y + 2 else "swim"
        if self.mode == 3:
            vx, vy = s["chunks"][0]["velocity"].values()
            a = dict(x=steer(gx + 0.5 - x - 0.08 * vx), y=steer(gy + 0.35 - y - 0.08 * vy))
        else:
            if self.act is None:
                self.task = dict(c, goal=[gx, gy], skill=skill)
                self.act = self.factory(self.task)
            skill = self.task["skill"]
            a = self.act(self.task, s, h[self.start :])
        self.log.append(dict(stage=self.stage, skill=skill, target=[gx, gy]))
        return a


def regression():
    c = next(c for c in real.cases(ROOMS) if c["source"] == "GW_A10")
    c["limit"] = 110
    net, cp = learn.load("local11")
    batch("W0", [c], lambda c: learn.controller(net, cp["arm"], c, select), real)
    for i in range(1, 5):
        batch("W" + str(i), [c], lambda c: Swim(c, i), real)


if __name__ == "__main__":
    regression()
