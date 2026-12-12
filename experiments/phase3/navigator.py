"""Online topology hints for narrow passages, shorelines and multilevel terrain.

Graph paths are proposals only. The native runner decides success independently.
"""

import heapq
import math

from .agent import stopped
from .core import explore, head, learn
from .models import Control
from .water import Swim


def path(grid, start, goal, water, avoid=()):
    tiles, vertical, horizontal, pairs, g = grid
    teleports = {tuple(a): tuple(b) for pair in pairs for a, b in (pair, pair[::-1])}
    queue = [(0.0, start)]
    distance = {start: 0.0}
    parent = {start: None}
    while queue:
        cost, current = heapq.heappop(queue)
        if current == goal:
            result = []
            while current is not None:
                result.append(current)
                current = parent[current]
            return result[::-1]
        if cost != distance[current]:
            continue
        x, y = current
        steps = [(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]
        if current in teleports:
            steps.append(teleports[current])
        for node in steps:
            a, b = node
            if not (0 <= a < tiles.shape[1] and 0 <= b < tiles.shape[0]):
                continue
            if tiles[b, a] == 1 or (tiles[b, a] == 4 and node not in teleports):
                continue
            weight = 1.0
            if teleports.get(current) == node:
                weight = 2.0
            elif b <= water:
                weight = 1.1 if b >= y else 1.4
            elif b > y and g and not vertical[b, a]:
                weight = 3.0 if not horizontal[b, a] else 1.5
            elif b == y and b > 1 and g and not horizontal[b, a] and tiles[b - 2, a] == 0:
                weight = 1.4
            candidate = cost + weight + (6.0 if node in avoid else 0.0)
            if candidate < distance.get(node, float("inf")):
                distance[node] = candidate
                parent[node] = current
                heapq.heappush(queue, (candidate, node))
    return []


def waypoint(route, grid):
    _, vertical, _, pairs, _ = grid
    mouths = {tuple(p) for pair in pairs for p in pair}
    if len(route) < 2:
        return "arrive", route[-1]
    x, y = route[0]
    dx, dy = route[1][0] - x, route[1][1] - y
    for j, (u, v) in enumerate(route[1:8], 1):
        if (u, v) in mouths:
            return "pipe", (u, v)
        if (u - x, v - y) != (j * dx, j * dy):
            return "turn", route[j - 1]
        if vertical[v, u] and dx and j < len(route) - 1 and route[j + 1][1] > v:
            return "pole", (u, v)
    return "straight", route[min(len(route) - 1, 7)]


class Navigator:
    def __init__(self, room, goal, net, cfg, soft=50):
        self.room, self.goal = room, tuple(goal)
        self.c = dict(room=room, goal=goal)
        self.grid = learn.layout(room)
        self.net, self.cfg, self.soft = net, cfg, soft
        self.log = []
        self.avoid = set()
        self.last_replan = -18
        self.ctrl = None
        self.hold_until = 0
        self.swim = None
        self.stage = None
        self.retries = 0

    def __call__(self, c, s, h):
        n = len(h)
        x, y = head(s)
        gx, gy = self.goal
        pos = (math.floor(x), math.floor(y))
        ix, iy = pos
        grid, v, beams, pairs, gravity = self.grid
        water = int(s["water_level"] / 20) if s["has_water"] else -1
        grounded = any(t["contact_y"] < 0 for t in s["chunks"])
        prev_jump = bool(h and h[-1][1]["jump"])
        reason = "start" if not n else "continue"
        if n == self.soft:
            reason = "soft-continue"
        if n - self.last_replan >= 18 and stopped(h, s):
            if self.log:
                self.avoid.add(tuple(self.log[-1]["target"]))
            self.last_replan = n
            self.retries += 1
            self.swim = None
            reason = "stalled"
        route = path(self.grid, pos, self.goal, water, self.avoid) if not s["shortcut"] else []
        typ, target = waypoint(route, self.grid) if route else ("direct", self.goal)
        px, py = target
        dx = explore.steer(px + 0.5 - x)
        dy = explore.steer(py + 0.5 - y)
        goal_dx = explore.steer(gx + 0.5 - x)
        age = n - self.last_replan
        skill = "walk"
        if s["shortcut"]:
            skill, action = "transport", {}
        elif typ == "pipe" and math.dist(pos, target) < 3:
            skill = "pipe"
            action = explore.option_policy(("pipe", target), self.c)(self.c, s, [])
        elif s["body_mode"] == "CorridorClimb" and len(route) > 1 and math.dist(pos, route[1]) == 1:
            skill = "shaft" if dy else "tunnel"
            action = dict(x=route[1][0] - ix, y=route[1][1] - iy, jump=n % 7 == 3)
        elif s["has_water"] and y < water + 2 and gy <= water + 2 and learn.sample(grid, gx, water) != 1:
            if self.swim is None:
                self.swim = Swim(self.c)
            action = self.swim(self.c, s, h)
            skill, target = self.swim.log[-1]["skill"], self.swim.log[-1]["target"]
        elif s["body_mode"] == "Swimming" or (self.stage == "shore" and not grounded):
            skill, target = "shore", self.goal
            action = dict(x=goal_dx, y=1, jump=n % 8 < 3)
        elif age < 5 and not s["can_wall_jump"]:
            skill = "reverse"
            action = dict(x=-goal_dx, y=1)
        elif not gravity:
            skill = "zero"
            action = dict(x=dx, y=dy, jump=n % 10 == 2)
        elif s["animation"] == "ClimbOnBeam":
            skill = "climb"
            if dy > 0 and not learn.sample(v, ix, iy + 1):
                skill = "launch"
                self.hold_until = n + 4
                action = dict(x=goal_dx, y=1, jump=not prev_jump)
            else:
                action = dict(x=dx if not dy else 0, y=dy, jump=bool(dx and not dy and not prev_jump))
        elif n < self.hold_until:
            skill = "flight"
            action = dict(x=dx or goal_dx, y=1, jump=True)
        elif gy > y and s["can_wall_jump"] and not prev_jump:
            skill = "wall"
            action = dict(x=1 if s["can_wall_jump"] > 0 else -1, jump=True)
        elif typ == "pole" or (learn.sample(v, ix, iy) and dy > 0):
            skill = "attach"
            action = dict(x=dx, y=1)
        elif (dy > 0 or (dx and learn.sample(grid, ix + dx, iy) == 1) or age == 5) and s["can_jump"]:
            skill = "jump"
            self.hold_until = n + 4
            action = dict(x=dx or goal_dx, y=1, jump=not prev_jump)
        elif dy < 0:
            skill = "drop"
            action = dict(x=dx, y=-1)
        elif (
            s["can_jump"]
            and abs(gx + 0.5 - x) > 3
            and gy >= iy - 1
            and any(learn.sample(grid, ix + j * goal_dx, iy - 2) == 0 for j in (1, 2))
        ):
            skill = "gap"
            if self.stage != "gap":
                self.ctrl = Control(dict(self.c, skill=skill), self.net, self.cfg)
                self.first = n
            action = self.ctrl(self.c, s, h[self.first :])
        else:
            action = dict(x=dx or goal_dx, y=1 if dy >= 0 else 0)
        if self.stage != skill and reason == "continue":
            reason = "switch"
        self.stage = skill
        self.log.append(
            dict(
                skill=skill,
                target=list(target),
                reason=reason,
                soft=self.soft,
                remaining=c["limit"] - n,
                retries=self.retries,
                route_length=len(route),
            )
        )
        return action
