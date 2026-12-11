"""Gymnasium interface for original Rain World k=2 physics."""
import hashlib
import math
import time

import gymnasium as gym
import numpy as np

from .tasks import BUDGET

OBS_VERSION = "e00-v1"
K = 2
GAMMA = 0.995
ACTIONS = tuple(dict(x=x, y=y, jump=jump)
                for x in (-1, 0, 1) for y in (-1, 0, 1) for jump in (False, True))
NEUTRAL = 8
SIZE = 21
BODY_MODES = ("Default", "Stand", "Crawl", "CorridorClimb", "WallClimb", "ClimbingOnBeam", "Stunned")
ANIMATIONS = ("None", "StandUp", "DownOnFours", "BellySlide", "Roll", "Flip", "RocketJump", "LedgeCrawl")
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
ACTION_VECTOR = np.eye(18, dtype=np.float32)


def center(state):
    a, b = state["chunks"]
    return tuple((a["position"][axis] + b["position"][axis]) / 40 for axis in ("x", "y"))


def one_hot(value, names):
    return [float(value == name) for name in names] + [float(value not in names)]


def decode(terrain):
    w, h = terrain["width"], terrain["height"]
    data = "".join(terrain["tiles"])
    cells = np.fromiter((ALPHABET.index(c) for c in data), dtype=np.uint8).reshape(h, w)
    kind = cells & 7
    grid = np.asarray([kind == 1, kind == 3, (cells & 8) != 0,
                       (cells & 16) != 0, np.ones_like(cells)], dtype=np.uint8)
    return grid, hashlib.sha256(f"{w}x{h}:{data}".encode()).hexdigest()


def layout_window(grid, x, y):
    radius = SIZE // 2
    _, height, width = grid.shape
    x0, y0 = max(0, x-radius), max(0, y-radius)
    x1, y1 = min(width, x+radius+1), min(height, y+radius+1)
    local = np.zeros((5, SIZE, SIZE), np.uint8)
    if x0 < x1 and y0 < y1:
        ox, oy = x0-x+radius, y0-y+radius
        local[:, oy:oy+y1-y0, ox:ox+x1-x0] = grid[:, y0:y1, x0:x1]
    return local


def observation(state, grid, target, action):
    x, y = center(state)
    ix, iy = math.floor(x), math.floor(y)
    body = [x-ix, y-iy, (target[0]-x)/10, (target[1]-y)/10, state["facing"]]
    for chunk in state["chunks"]:
        body.extend((chunk["position"]["x"]/20-x, chunk["position"]["y"]/20-y,
                     chunk["velocity"]["x"]/20, chunk["velocity"]["y"]/20,
                     chunk["contact_x"], chunk["contact_y"]))
    body.extend(state[key]/scale for key, scale in
                (("can_jump", 10), ("can_wall_jump", 10), ("want_to_jump", 10),
                 ("charge", 20), ("jump_boost", 10)))
    body += one_hot(state["body_mode"], BODY_MODES) + one_hot(state["animation"], ANIMATIONS)
    body.extend(ACTION_VECTOR[action])
    return {"body": np.asarray(body, dtype=np.float32), "terrain": layout_window(grid, ix, iy)}


def potential(center_xy, target):
    return -0.2 * min(math.dist(center_xy, target) / 10, 1.0)


def supported(state, task, grid):
    x, y = center(state)
    tx, ty = task["target"]
    if abs(x-tx) > 0.70 or abs(y-ty) > 0.80:
        return False
    floor = task["floor"]
    for chunk in state["chunks"]:
        cx = math.floor(chunk["position"]["x"]/20)
        cy = chunk["position"]["y"]/20
        if (chunk["contact_y"] == -1 and abs(cy-floor-1) < 0.9
                and 0 <= cx < grid.shape[2] and grid[0, floor, cx]):
            return True
    return False


class Environment(gym.Env):
    def __init__(self, bridge, select=None, *, shaping=True):
        self.bridge, self.select, self.shaping = bridge, select, shaping
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Dict({
            "body": gym.spaces.Box(-np.inf, np.inf, (22 + len(BODY_MODES) + len(ANIMATIONS) + 2 + len(ACTIONS),), np.float32),
            "terrain": gym.spaces.Box(0, 1, (5, SIZE, SIZE), np.uint8),
        })
        self.cache = {}
        self.done = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        task = options["task"] if options and "task" in options else self.select(self.np_random)
        self.task = task
        self.bridge.load_room(task["room"])
        start = time.perf_counter()
        self.state = self.bridge.reset(spawn=tuple(task["spawn"]), seed=int(task["seed"]))
        self.reset_s = time.perf_counter() - start
        self.game_reset_ms = self.bridge.last_reset_ms
        if (self.state["tick"] != 0 or self.state["room"] != task["room"] or self.state["dead"]
                or any(self.state["input"][key] != value for key, value in ACTIONS[NEUTRAL].items())):
            raise RuntimeError("Reset did not return a neutral, live tick 0 in the selected room.")
        if task["room"] not in self.cache:
            self.cache[task["room"]] = decode(self.bridge.terrain())
        self.grid, self.terrain_hash = self.cache[task["room"]]
        self.start_tick = 0
        self.stable = 0
        self.done = False
        self.phi = potential(center(self.state), task["target"])
        return observation(self.state, self.grid, task["target"], NEUTRAL), self.info()

    def info(self, **values):
        return dict(task_id=self.task["id"], course=self.task["course"], room=self.task["room"],
                    seed=self.task["seed"], geometry=self.task["geometry"], spawn=self.task["spawn"],
                    target=self.task["target"], terrain_hash=self.terrain_hash,
                    tick=self.state["tick"], game_clock=self.state["game_clock"], **values)

    def step(self, action):
        if self.done or not self.action_space.contains(action):
            raise ValueError("Step requires a live episode and a valid action.")
        before = self.state
        start = time.perf_counter()
        reply = self.bridge.step(ACTIONS[action], K)
        bridge_s = time.perf_counter() - start
        self.state = reply["state"]
        ticks = reply["actual_ticks"]
        frames = reply["frames"]
        if (not 1 <= ticks <= K or len(frames) != ticks or self.state != frames[-1]
                or any(frame["room"] != self.task["room"] or frame["tick"] != before["tick"] + i
                       or frame["game_clock"] != before["game_clock"] + i
                       or any(frame["requested"][key] != value for key, value in ACTIONS[action].items())
                       for i, frame in enumerate(frames, 1))):
            raise RuntimeError("Protocol step/clock/room/action mismatch.")
        success_tick = None
        for frame in frames:
            self.stable = self.stable + 1 if supported(frame, self.task, self.grid) and not frame["dead"] else 0
            if self.stable == 2 and success_tick is None:
                success_tick = frame["tick"]
        if reply["termination"] != "tick_limit" or ticks != K or self.state["dead"]:
            raise RuntimeError(f"Unexpected arena outcome in safe E00 room: {reply['termination']}")
        success = success_tick is not None
        timeout = not success and self.state["tick"] - self.start_tick >= BUDGET[self.task["course"]]
        self.done = success or timeout
        phi = 0 if success else potential(center(self.state), self.task["target"])
        raw = float(success)
        shaped = GAMMA * phi - self.phi if self.shaping else 0.0
        self.phi = phi
        obs_start = time.perf_counter()
        obs = observation(self.state, self.grid, self.task["target"], action)
        return obs, raw + shaped, success, timeout, self.info(
            actual_ticks=ticks, success=success, success_tick=success_tick,
            end="SUCCESS" if success else "TIMEOUT" if timeout else None,
            raw_reward=raw, shaping_reward=shaped, bridge_s=bridge_s,
            game_ms=reply["elapsed_ms"], observation_s=time.perf_counter()-obs_start, frames=frames,
        )
