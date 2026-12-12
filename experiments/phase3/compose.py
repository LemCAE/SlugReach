"""Unseen held-out families and a goal-only executor for mixed media."""

from math import dist

import torch

from environments.generators.room import generate

from . import aquatic, models
from .agent import Agent, stopped
from .core import ROOMS, batch, explore, head, learn, real
from .navigator import Navigator


def make(family, i):
    name = f"LAB_P3_JOIN_{family.upper()}_{i}"
    p = generate(ROOMS, name, "flat")
    lines = p.read_text().splitlines()
    cells = lines[11].split("|")
    mirror = i % 2

    def x(a):
        return 63 - a if mirror else a

    def fill(a, b, lo, hi, kind):
        for u in range(a, b + 1):
            for y in range(lo, hi + 1):
                cells[x(u) * 38 + 37 - y] = kind

    edge = 16 + i
    spawn = [x(edge - 5 - i % 3), 4]
    gx = edge + 14 + i % 3
    gy = 11 + i % 3
    if family == "wetpole":
        level = 13 + i % 3
        lines[1] = f"64*38|{level}|0"
        spawn[1] = level
        gx = edge + 7 + i % 3
        gy = level + 6
        fill(edge, edge + 1 + i % 3, level - 2 - i % 2, level + 6, "1")
    elif family == "pipepole":
        exit_x = gx - 4
        fill(edge, exit_x, 2, 2, "1,3")
        for a in (edge, exit_x):
            fill(a, a, 3, 3, "4,3")
        fill(edge + 4, edge + 5, 4, 36, "1")
    elif family == "twogap":
        for a in (edge, edge + 8 + i % 2):
            fill(a, a + 1 + i % 3, 1, 3, "0")
    else:
        raise KeyError(family)
    fill(gx, gx, 4, gy + 5, "0,1")
    lines[11] = "|".join(cells)
    p.write_text("\n".join(lines) + "\n")
    return dict(
        room=name,
        skill=family,
        seed=49830 + 100 * i + edge,
        spawn=spawn,
        goal=[x(gx), gy],
        split="composition",
        limit=175,
        soft=85,
        prefix=[[dict(x=1 if mirror else -1), 5]] if i >= 4 else [],
    )


def load_diver():
    net = aquatic.network()
    net.load_state_dict(torch.load(aquatic.DEST, weights_only=True)["model"])
    return net


class Compose:
    """Use the learned diver below obstacles, transfer to climb on contact, rescan after a landing."""

    def __init__(self, room, goal, net, cfg, diver, soft=85):
        self.room, self.goal, self.diver, self.soft = room, goal, diver, soft
        self.kind, self.poles, _, self.pairs, _ = learn.layout(room)
        self.navigator = Navigator(room, goal, net, cfg, soft)
        self.log = []
        self.start = self.hold = self.retries = 0
        self.stage = self.ctrl = None
        self.used_pipe = False

    def choose(self, s):
        x, y = head(s)
        gx, gy = self.goal
        if not self.poles[gy, gx]:
            return "navigate", self.goal
        if not self.used_pipe:
            entries = [
                (dist((x, y), a) + dist(b, self.goal), a)
                for pair in self.pairs
                for a, b in (pair, pair[::-1])
                if dist(b, self.goal) < dist((x, y), self.goal)
            ]
            if entries:
                return "pipe", list(min(entries)[1])
        if s["has_water"] and y < s["water_level"] / 20 + 1.5 and abs(gx + 0.5 - x) > 2:
            return "swim", [gx, int(s["water_level"] / 20)]
        if abs(gx + 0.5 - x) < 2.1 or s["animation"] == "ClimbOnBeam":
            return "pole", self.goal
        sign = 1 if gx + 0.5 > x else -1
        row = max(1, int(min(y, 5)) - 2)
        for i in range(int(x), gx, sign):
            if self.kind[row, i] == 0:
                end = next((u for u in range(i, gx + sign, sign) if self.kind[row, u] == 1), gx)
                return "gap", [end, 5]
        return "pole", self.goal

    def __call__(self, c, s, h):
        x, y = head(s)
        n = len(h)
        ground = any(b["contact_y"] == -1 for b in s["chunks"])
        reason = "continue"
        if s["shortcut"]:
            self.used_pipe = True
        elif not self.stage:
            reason = "start"
        elif self.stage == "pipe" and self.used_pipe:
            reason = "exit"
        elif self.stage == "swim" and abs(x - self.goal[0] - 0.5) < 1.7:
            reason = "pole-near"
        elif self.stage == "gap" and ground and abs(x - self.target[0] - 0.5) < 1.8:
            reason = "landed"
        elif self.stage != "navigate" and n - self.start >= 18 and stopped(h, s):
            reason = "stalled"
            self.retries += 1
        elif n == self.soft:
            reason = "soft-continue"
            if n - self.start > 24 and dist(head(h[-24][0]), (x, y)) < 1.4:
                reason = "soft-replan"
                self.retries += 1
        if reason not in ("continue", "soft-continue"):
            self.stage, self.target = self.choose(s)
            self.start = n
            if self.stage == "pipe":
                self.ctrl = explore.option_policy(
                    ("pipe", self.target), dict(goal=self.goal, room=self.room)
                )
            elif self.stage == "swim":
                self.wet_task = dict(room=self.room, goal=self.target)
                self.ctrl = aquatic.diver(self.wet_task, self.diver)
        gx, gy = self.target
        sign = explore.steer(gx + 0.5 - x)
        if self.stage == "navigate":
            a = self.navigator(c, s, h)
        elif s["shortcut"]:
            a = {}
        elif self.stage == "pipe":
            a = self.ctrl(c, s, h[self.start :])
        elif self.stage == "swim":
            a = self.ctrl(self.wet_task, s, h[self.start :])
        elif self.stage == "gap":
            if ground and n >= self.hold and sign:
                edge = next((i for i in range(int(x), gx, sign) if self.kind[3, i] == 0), None)
                if edge != None and abs(edge + (sign < 0) - x) < 1.1 and s["can_jump"]:
                    self.hold = n + 4
            a = dict(x=sign, jump=n < self.hold, y=1 if n - self.start < 3 else 0)
        else:
            attached = s["animation"] == "ClimbOnBeam"
            a = dict(
                x=0 if attached else sign,
                y=1 if gy + 0.5 >= y or not attached else -1,
                jump=not attached and s["body_mode"] == "Swimming" and (n - self.start) % 10 == 4,
            )
        info = dict(
            skill=self.stage,
            target=self.target,
            reason=reason,
            soft=self.soft,
            remaining=c["limit"] - n,
            retries=self.retries,
        )
        if self.stage == "navigate":
            info.update(self.navigator.log[-1])
        elif self.stage == "swim" and self.ctrl.log:
            info.update(self.ctrl.log[-1])
        self.log.append(info)
        return a


def benchmark():
    tasks = [make(f, i) for f in ("pipepole", "wetpole", "twogap") for i in range(6)]
    net, cfg = models.load("timed")
    diver = load_diver()
    for mode, build in (
        ("A4", lambda c: Agent(c["room"], c["goal"], net, cfg, 85)),
        ("topology", lambda c: Navigator(c["room"], c["goal"], net, cfg, 85)),
        ("compose", lambda c: Compose(c["room"], c["goal"], net, cfg, diver)),
    ):
        batch("join-" + mode, tasks, build, real)


if __name__ == "__main__":
    benchmark()
