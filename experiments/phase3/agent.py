"""Goal-only hierarchical controller. Episode and option state live in one instance."""

from math import dist

import numpy as np

from .core import explore, head, learn
from .models import Control
from .water import Swim


def stopped(h, s):
    if len(h) < 18:
        return False
    window = [t for t, _ in h[-18:]] + [s]
    if any(t["shortcut"] or t["charge"] > 0 for t in window):
        return False
    return dist(head(window[0]), head(s)) < 0.8


class Agent:
    def __init__(self, room, goal, net, cfg, soft=50, replan=True):
        self.c = dict(room=room, goal=goal)
        self.kind, self.v, self.h, self.pairs, self.gravity = learn.layout(room)
        self.net, self.cfg = net, cfg
        self.soft, self.replan = soft, replan
        self.start = 0
        self.log = []
        self.option = None
        self.retries = 0
        self.exited = False
        self.candidates = []

    def choose(self, s, h):
        gx, gy = self.c["goal"]
        x, y = head(s)
        direction = 1 if gx + 0.5 > x else -1
        ix = int(x)
        if s["has_water"] and y < s["water_level"] / 20 + 1.8 and gy <= s["water_level"] / 20 + 1.8:
            return "water", [gx, gy]
        if self.pairs and not self.exited:
            field = learn.potential(self.c["room"], (gx, gy), 9)
            self.candidates = sorted(
                [
                    [float(field[b, a]), [a, b]]
                    for pair in self.pairs
                    for (a, b), other in (pair, pair[::-1])
                    if dist((x, y), (a, b)) < 10 and dist(other, (gx, gy)) < dist((x, y), (gx, gy))
                ],
                reverse=True,
            )
            if self.candidates:
                return "pipe", self.candidates[0][1]
        if gy > y + 1 and self.v[gy, gx]:
            poles = [i for i in range(ix, gx, direction) if self.v[gy, i] and abs(i - gx) >= 2]
            if poles:
                first = poles[0]
                holes = any(self.kind[max(0, int(y) - 2), i] == 0 for i in range(ix, first, direction))
                return ("combo" if holes else "pole"), [first, max(6, gy - 2)]
        skill = explore.select(self.c, s, h)
        if skill == "walk" and gy >= y and np.any(self.kind[int(y), min(ix, gx) : max(ix, gx)] == 1):
            skill = "ledge"
        return skill, [gx, gy]

    def begin(self, skill, target, n):
        self.option, self.target, self.start = skill, target, n
        self.task = dict(self.c, skill=skill, goal=target)
        if skill == "water":
            self.ctrl = Swim(self.c)
        elif skill == "pipe":
            self.ctrl = explore.option_policy(("pipe", target), self.c)
        elif skill == "recover":
            self.ctrl = explore.option_policy(
                ("reverse" if self.retries % 2 else "jump", target), self.c
            )
        else:
            self.ctrl = Control(self.task, self.net, self.cfg)

    def __call__(self, c, s, h):
        n = len(h)
        x, y = head(s)
        gx, gy = self.c["goal"]
        age = n - self.start
        reason = "continue"
        if self.option is None:
            self.begin(*self.choose(s, h), n)
            reason = "start"
        elif (
            self.option in ("combo", "pole")
            and self.target != [gx, gy]
            and (
                s["animation"] == "ClimbOnBeam"
                and abs(x - self.target[0] - 0.5) < 0.7
                and y >= self.target[1] - 2
            )
        ):
            self.begin("transfer", [gx, gy], n)
            reason = "attached"
        elif s["shortcut"]:
            self.exited = True
        elif self.option == "pipe" and self.exited:
            self.begin("walk", [gx, gy], n)
            reason = "exit"
        elif self.option == "recover" and age >= 16:
            self.begin(*self.choose(s, h), n)
            reason = "replan"
        elif self.replan and age >= 18 and stopped(h, s):
            self.retries += 1
            self.begin("recover", [gx, gy], n)
            reason = "stalled"
        elif n == self.soft:
            reason = "soft-continue"
        action = self.ctrl(self.task, s, h[self.start :])
        info = dict(
            skill=self.option,
            target=self.target,
            reason=reason,
            age=n - self.start,
            remaining=c["limit"] - n,
            retries=self.retries,
            soft=self.soft,
        )
        if self.option == "water":
            info.update(self.ctrl.log[-1])
        elif isinstance(self.ctrl, Control):
            info["confidence"] = self.ctrl.log[-1]["confidence"]
        if reason == "start":
            info["candidates"] = self.candidates
        self.log.append(info)
        return action
