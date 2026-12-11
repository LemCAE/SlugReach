"""Scripted teacher and reproducible trace recording."""
from collections import Counter
import gzip
import json
import time

import numpy as np

from .environment import ACTIONS, center
from .tasks import COURSES

# Distance before the near edge in tiles; hold duration in k=2 decisions.
VARIANTS = ((0.90, 4), (0.55, 5), (1.25, 3), (0.35, 3), (1.60, 5),
            (0.75, 2), (1.10, 6), (0.20, 6))


class Teacher:
    def __init__(self, task, variant):
        self.task = task
        self.distance, self.hold = VARIANTS[variant]
        self.jump_left = 0
        self.jumped = False

    def __call__(self, state):
        x, _ = center(state)
        d = self.task["direction"]
        geo = self.task["geometry"]
        width = geo["gap"]
        edge = geo["feature_x"] + (width if d < 0 else 0)
        remaining = (self.task["target"][0] - x) * d
        jump = False
        if (self.task["course"] != "T01" and not self.jumped and
                (edge-x)*d <= self.distance and state["can_jump"] > 0):
            self.jumped = True
            self.jump_left = self.hold
        if self.jump_left:
            jump = True
            self.jump_left -= 1
        x_input = d if remaining > .18 else -d if remaining < -.45 else 0
        return ACTIONS.index(dict(x=x_input, y=0, jump=jump))


def episode(env, task, choose, *, capture=True, show=None):
    obs, info = env.reset(options={"task": task})
    initial = env.state
    actions, frames = [], []
    raw = shaping = 0.
    while True:
        action = int(choose(obs, env.state, len(actions)))
        obs, _, terminated, truncated, info = env.step(action)
        actions.append(action)
        if capture:
            frames.extend(info["frames"])
        if show:
            show(action, info, env.state)
        raw += info["raw_reward"]
        shaping += info["shaping_reward"]
        if terminated or truncated:
            return dict(task=task, terrain_hash=info["terrain_hash"], initial=initial if capture else None,
                        actions=actions if capture else None, frames=frames if capture else None,
                        success=info["success"], end=info["end"], success_tick=info["success_tick"],
                        ticks=info["tick"], decisions=len(actions), reset_s=env.reset_s,
                        raw_reward=raw, shaping_reward=shaping)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def put(handle, value):
    handle.write(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")
    handle.flush()


def read_traces(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def attempt(env, task, variant, trace=True):
    controller = Teacher(task, variant)
    return episode(env, task, lambda _obs, state, _i: controller(state), capture=trace)


def collect(env, manifest, run, seed, demos, live):
    rng = np.random.default_rng(seed + 11)
    live.phase("E00.2 SCAN", f"seed={seed}; {len(VARIANTS)} normal jump timings; train rooms only")
    counters = Counter()
    with (run / "attempts.jsonl").open("w", encoding="utf-8", buffering=1) as audit:
        def log_attempt(kind, trace, variant, storage_s=0):
            course = trace["task"]["course"]
            for key, amount in (("attempts", 1), ("successes", int(trace["success"])),
                                (trace["end"], 1), ("ticks", trace["ticks"])):
                counters[kind, course, key] += amount
            put(audit, {key: value for key, value in trace.items()
                        if key not in ("initial", "frames", "actions")}
                | dict(stage=kind, variant=variant, storage_s=storage_s))

        def report(kind, start, target=None):
            elapsed = time.monotonic()-start
            total = sum(counters[kind, c, "attempts"] for c in COURSES)
            details, metrics = {}, {}
            for c in COURSES:
                row = {key: counters[kind, c, key] for key in
                       ("attempts", "successes", "SUCCESS", "TIMEOUT", "ticks")}
                row["rate"] = row["successes"] / max(1, row["attempts"])
                details[c] = row
                metrics.update({f"teacher/{kind}/{c}/{k}": v for k, v in row.items()})
            successes = sum(row["successes"] for row in details.values())
            live.emit("PROGRESS", f"{kind} success={successes}/{target or total}; "
                      f"attempts/s={total/max(elapsed, .001):.2f} {details}",
                      step=total, scalars=metrics, counts=details)

        ranked = {}
        scan_start = time.monotonic()
        for course in COURSES:
            rooms = {}
            for task in manifest["train"]:
                if task["course"] == course:
                    rooms.setdefault(task["room"], []).append(task)
            teams = [(list(rooms.values())[index], direction)
                     for index in (1, 2, 3, 4) for direction in (1, -1)]
            probes = [next(t for t in cases if t["direction"] == direction)
                      for cases, direction in teams]
            passes = Counter()
            for variant in range(len(VARIANTS) if course != "T01" else 1):
                live.operation = f"scan {course} timing {VARIANTS[variant]}"
                for task in probes:
                    result = attempt(env, task, variant, trace=False)
                    log_attempt("scan", result, variant)
                    passes[variant] += int(result["success"])
                    if time.monotonic()-live.last > 6:
                        report("scan", scan_start)
            ranked[course] = [v for v, n in passes.most_common() if n]
            live.emit("TIMINGS", f"{course} {dict(passes)} of {len(probes)}; ranked={ranked[course]}",
                      course=course, successes_by_variant=dict(passes), denominator=len(probes))
            if not ranked[course]:
                raise RuntimeError(f"No successful teacher timing for {course}")
            for task in probes:
                trial = attempt(env, task, ranked[course][0])
                log_attempt("repeat", trial, ranked[course][0])
                if trial["success"]:
                    break
            else:
                raise RuntimeError(f"Successful scan did not reproduce for {course}")
            again = attempt(env, task, ranked[course][0])
            log_attempt("repeat", again, ranked[course][0])
            if trial["frames"] != again["frames"]:
                raise RuntimeError(f"Repeated teacher frames diverged for {task['id']}")
            dump(run / f"scan-{course}.json", trial)
        dump(run / "teacher_variants.json", ranked)
        report("scan", scan_start)

        for split in ("validation", "test", "train"):
            start = time.monotonic()
            selected = []
            max_per_course = {c: demos//3 + (i < demos % 3) for i, c in enumerate(COURSES)}
            goals = max_per_course if split == "train" else Counter(t["course"] for t in manifest[split])
            live.phase("E00.3 TEACHER" if split != "test" else "E00.2 CONFIRM",
                       f"{split} targets={dict(goals)}; seed={seed}; {run / (split + '.jsonl.gz')}")
            with gzip.open(run / f"{split}.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as store:
                for course in COURSES:
                    candidates = [t for t in manifest[split] if t["course"] == course]
                    if split == "train":
                        rng.shuffle(candidates)
                    for task in candidates:
                        variants = ranked[course].copy()
                        if split == "train":
                            # Vary timing while keeping the measured, plausible region first.
                            first = int(rng.choice(variants[:3]))
                            variants.remove(first)
                            variants.insert(0, first)
                        first_success = False
                        for offset, variant in enumerate(variants):
                            live.operation = f"{split} {task['id']} variant={variant}"
                            result = attempt(env, task, variant)
                            if offset == 0:
                                first_success = result["success"]
                            tick = time.monotonic()
                            if result["success"]:
                                put(store, result | dict(variant=variant))
                                selected.append(task | dict(teacher_variant=variant, teacher_first=first_success,
                                                           terrain_hash=result["terrain_hash"]))
                            log_attempt(split, result, variant, time.monotonic()-tick)
                            if time.monotonic()-live.last > 6:
                                report(split, start, sum(goals.values()))
                            if result["success"]:
                                break
                        if counters[split, course, "successes"] >= goals[course]:
                            break
                    if not counters[split, course, "successes"]:
                        raise RuntimeError(f"No confirmed {split} tasks for {course}")
            dump(run / f"{split}_tasks.json", selected)
            report(split, start, sum(goals.values()))
        dump(run / "teacher_counts.json", {"/".join(k): v for k, v in counters.items()})
