"""P02 live workload recorder. Reuse the exact P01 courses and comparisons."""
import json
import statistics
import time

import psutil

from tools import p01


class Recorder(p01.TimedBridge):
    def __init__(self, endpoint, raw, profiling, live):
        self.live = live
        if not profiling:
            raise ValueError("P02 requires --profile")
        super().__init__(endpoint, raw, profiling)
        self.game = psutil.Process(json.loads(endpoint.read_text())["pid"])
        self.game.cpu_percent()
        self.started = self.last = time.monotonic()
        self.window = []
        self.resets = self.steps = 0

    def _request(self, op, **payload):
        try:
            reply = super()._request(op, **payload)
        except Exception as error:
            self.live.emit("ERROR", f"{op} resets={self.resets} errors={self.errors} {error}")
            raise
        if op == "reset":
            self.resets += 1
            self.metrics = reply["reset_metrics"]
        self.steps += op == "step"
        self.window.append(self.samples[self.phase][-1])
        now = time.monotonic()
        if now - self.last >= 6 and self.resets:
            def median(operation):
                return statistics.median([r["wall_ms"] for r in self.window if r["op"] == operation] or [0])

            memory = self.game.memory_info()
            speed = sum(r["op"] == "step" for r in self.window)/(now-self.last)
            data = dict(resets=self.resets, steps=self.steps, private=memory.private, rss=memory.rss,
                        cpu=self.game.cpu_percent(), threads=self.game.num_threads(),
                        cpu_mhz=psutil.cpu_freq().current, window_s=now-self.last, speed=speed)
            self.live.emit("WINDOW", f"{self.phase} hard resets={self.resets} STEP={self.steps} "
                      f"{speed:.1f}/{self.steps/(now-self.started):.1f} step/s window/total "
                      f"P50 RESET={median('reset'):.2f} STEP={median('step'):.2f}ms "
                      f"private={memory.private/2**20:.0f}MiB old={self.metrics['old_rooms']} "
                      f"errors={self.errors}", **data)
            self.window.clear()
            self.last = now
        if self.phase == "soak":
            # Keep detailed counters on disk, not in the long-running Python heap.
            self.samples[self.phase][-1]["profile"] = None
        return reply


def pollution(bridge, live, args):
    from tools.p01 import relative_clock
    bridge.phase = "pollution"
    live.phase("pollution", "hard reset after airborne motion and held jump")
    bridge.load_room("LAB_FLAT_01")

    def replay():
        initial = bridge.reset(seed=42)
        result = bridge.step({"x": 1}, ticks=48)
        assert result["actual_ticks"] == 48
        return [relative_clock(f, initial["game_clock"]) for f in [initial, *result["frames"]]]

    baseline = replay()
    airborne = []
    for direction in (-1, 1):
        for seed in (7, 42, -1):
            bridge.reset(seed=seed)
            bridge.step(ticks=40)
            state = bridge.step({"x": direction, "jump": True}, ticks=5)["state"]
            assert state["input"]["jump"] and all(
                c["contact_y"] == 0 and c["velocity"]["y"] > 0 for c in state["chunks"])
            airborne.append(state)
            assert replay() == baseline
    from experiments.e00.environment import Environment, NEUTRAL
    from experiments.e00.teacher import attempt, episode, read_traces

    env = Environment(bridge)
    case = next(t for t in read_traces(args.source / "test.jsonl.gz") if t["task"]["course"] == "T01")
    task = case["task"]

    def win():
        trial = attempt(env, task, case["variant"])
        assert trial["success"] and env.done
        clock = trial["initial"]["game_clock"]
        return dict(frames=[relative_clock(f, clock) for f in [trial["initial"], *trial["frames"]]],
                    actions=trial["actions"], reward=trial["raw_reward"], shaping=trial["shaping_reward"],
                    end=trial["end"], success_tick=trial["success_tick"])

    reference = win()
    assert win() == reference
    timeout = episode(env, task, lambda *_: NEUTRAL)
    assert timeout["end"] == "TIMEOUT" and env.done
    assert win() == reference
    live.emit("RESULT", "6/6 airborne resets identical, teacher identical after success and timeout")
    return dict(airborne=airborne, reference=baseline, win=reference, timeout_ticks=timeout["ticks"])


if __name__ == "__main__":
    from tools.p02_arena import probe
    p01.main(recorder=Recorder, extra_stages={"arena": probe, "pollution": pollution})
