"""Fixed paired conditions and native-input teacher for E00-B."""
from pathlib import Path

from environments.generators.room import generate
from experiments.e00.environment import ACTIONS, NEUTRAL, Environment, center
from experiments.e00.teacher import VARIANTS

SEED = 20261212
# (takeoff distance in tiles, jump hold in two-tick decisions, charged pounce)
TIMINGS = tuple((*v, False) for v in VARIANTS) + (
    (0.10, 8, False), (0.65, 8, False),
    (1.55, 0, True), (2.00, 0, True), (1.15, 0, True),
)


def action(x=0, y=0, jump=False):
    return ACTIONS.index(dict(x=x, y=y, jump=jump))


def build(directory):
    tasks = []

    def add(group, level, layout, approach=6, prefix=None):
        room = "LAB_E00B_" + "_".join(f"{k[0].upper()}{x}W{w}H{h}" for k, x, w, h in layout)
        if not (Path(directory) / (room + ".txt")).is_file():
            generate(directory, room, "flat", features=layout)
        first = layout[0][1]
        _, edge, width, _ = layout[-1]
        last = edge + width
        for direction in (1, -1):
            start, finish = ((first-approach, last+5) if direction == 1
                             else (last+approach-1, first-6))
            seed = SEED + direction
            actions = prefix(direction) if prefix else []
            task = dict(id=f"{group}-{level}-{'right' if direction == 1 else 'left'}",
                        group=group, level=level, course="T03" if any(f[0] == "gap" for f in layout) else "T02",
                        room=room, spawn=[start, 4], target=[finish+.5, 4.58], floor=3,
                        geometry={"features": layout}, seed=seed, direction=direction, prefix=actions)
            tasks.append(task)

    for width in (3, 4, 5):
        add("wide", str(width), [("gap", 30, width, 0)])
    for height in (2, 3):
        add("high", str(height), [("bump", 30, 1, height)])
    gap = [("gap", 30, 2, 0)]
    for distance in (1, 2, 4, 8):
        add("approach", str(distance), gap, approach=distance)
    add("state-control", "settled", gap, approach=6, prefix=lambda d: [NEUTRAL]*14)
    for speed in (1, -1):
        # Equal duration to control. A native run supplies forward or backward momentum.
        add("velocity", "forward" if speed == 1 else "backward", gap,
            prefix=lambda d: [NEUTRAL]*8 + [action(d*speed)]*6)
    add("pose", "crouched", gap, prefix=lambda d: [NEUTRAL]*8 + [action(y=-1)]*6)
    add("pose", "airborne", gap,
        prefix=lambda d: [NEUTRAL]*8 + [action(jump=True)]*4 + [NEUTRAL]*2)
    for spacing in (4, 6, 8):
        add("double", str(spacing), [("bump", 26, 1, 1), ("bump", 27+spacing, 1, 1)])
    for spacing in (4, 7):
        add("mixed", str(spacing), [("bump", 26, 1, 1), ("gap", 27+spacing, 3, 0)])
    return tasks


def opening_differences(state, prefix, reference):
    initial = reference["initial"]
    origin_shift = state["game_clock"] - initial["game_clock"]
    changed = [key for key, value in initial.items()
               if key != "game_clock" and state.get(key) != value]
    expected = reference.get("prefix_frames", [])
    if len(prefix) != len(expected) or any(
        actual["game_clock"] - prior["game_clock"] != origin_shift
        or any(actual.get(key) != value for key, value in prior.items() if key != "game_clock")
        for actual, prior in zip(prefix, expected)
    ):
        changed.append("prefix_frames")
    return changed, origin_shift


class DiagnosticEnvironment(Environment):
    reference = None
    on_reset_mismatch = None

    def reset(self, *, seed=None, options=None):
        for attempt in range(1, 5):
            obs, info = self.prepare(seed=seed, options=options)
            if self.reference is None:
                return obs, info
            changed, _ = opening_differences(self.state, self.prefix_frames, self.reference)
            if self.terrain_hash != self.reference["terrain_hash"]:
                raise RuntimeError(f"Terrain hash changed for {self.task['id']}")
            if not changed:
                return obs, info
            if self.on_reset_mismatch:
                values = {key: (self.reference["initial"].get(key), self.state.get(key))
                          for key in changed if key != "prefix_frames"}
                self.on_reset_mismatch(attempt, changed, values)
        raise RuntimeError(f"Repeated reset could not reproduce the certified opening: {self.task['id']}")

    def prepare(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.spawn_state = self.state
        self.prefix_frames = []
        for decision in self.task.get("prefix", ()):
            obs, _, terminated, truncated, info = self.step(decision)
            if terminated or truncated:
                raise RuntimeError(f"Prefix ended the task before handoff: {self.task['id']}")
            self.prefix_frames.extend(info["frames"])
        self.start_tick = self.state["tick"]
        self.stable = 0
        return obs, info


class DiagnosticTeacher:
    def __init__(self, task, variant):
        self.task = task
        self.distance, self.hold, self.pounce = TIMINGS[variant]
        direction = task["direction"]
        features = task["geometry"]["features"]
        self.edges = ([(x, x+w) for _, x, w, _ in features] if direction > 0
                      else [(x+w, x) for _, x, w, _ in reversed(features)])
        self.index = 0
        self.jump_left = 0
        self.jumped = False
        self.phase = "approach"
        self.frames = 0

    def __call__(self, _obs, state, _i):
        x, _ = center(state)
        d = self.task["direction"]
        remaining = (self.task["target"][0] - x) * d
        direction = d if remaining > .18 else -d if remaining < -.45 else 0
        if self.index < len(self.edges):
            near, far = self.edges[self.index]
            if (x-far)*d > .55:
                self.index += 1
                self.jumped = False
                self.jump_left = 0
                self.phase = "approach"
        if self.index == len(self.edges):
            return action(direction)

        near, _ = self.edges[self.index]
        if self.phase == "crouch":
            self.frames += 1
            if self.frames < 4:
                return action(y=-1)
            self.phase = "charge"
            self.frames = 0
        if self.phase == "charge":
            self.frames += 1
            if state["charge"] < 20 and self.frames < 18:
                return action(jump=True)
            self.phase = "launched"
            return action(d)
        if not self.jumped and (near-x)*d <= self.distance and state["can_jump"] > 0:
            self.jumped = True
            if self.pounce:
                self.phase = "crouch"
                self.frames = 0
                return action(d, -1)
            self.jump_left = self.hold
        if self.jump_left:
            self.jump_left -= 1
            return action(direction, jump=True)
        return action(direction)
