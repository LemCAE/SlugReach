"""Measure P01 against a live SlugReach endpoint and retain per-call data."""
import argparse
from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import statistics
import threading
import time

from experiments.e00.live import Live
from simulator.bridge import RainWorldEnvironment
from tools.benchmark import sample_gpu, sample_process_gpu


def summary(values):
    ordered = sorted(values)

    def percentile(p):
        rank = (len(ordered) - 1) * p
        low = int(rank)
        return ordered[low] + (ordered[min(low + 1, len(ordered) - 1)] - ordered[low]) * (rank - low)

    return dict(n=len(ordered), mean=statistics.mean(ordered), p50=percentile(.5),
                p95=percentile(.95), p99=percentile(.99))


class TimedBridge(RainWorldEnvironment):
    def __init__(self, endpoint, raw, profiling):
        super().__init__(endpoint)
        self.raw = raw
        self.profiling = profiling
        self.phase = "setup"
        self.samples = defaultdict(list)
        self.errors = 0

    def _request(self, op, **payload):
        start = time.perf_counter()
        try:
            if self.profiling:
                payload["profile"] = True
            result = super()._request(op, **payload)
        except Exception:
            self.errors += 1
            raise
        row = dict(phase=self.phase, op=op, wall_ms=(time.perf_counter()-start)*1e3,
                   actual_ticks=result["actual_ticks"], elapsed_ms=result["elapsed_ms"],
                   profile=result.get("profile"))
        if op == "reset":
            row.update(metrics=result.get("reset_metrics"), room=payload["room"], room_load_ms=result["room_load_ms"],
                       reset_kind=result.get("reset_kind", "hard"))
        self.samples[self.phase].append(row)
        self.raw.write(json.dumps(row, separators=(",", ":")) + "\n")
        return result


def phase(bridge, live, name, count, operation):
    bridge.phase = name
    live.phase(name, f"requests={count}; training; errors={bridge.errors}")
    start = last = time.perf_counter()
    for i in range(count):
        operation(i)
        now = time.perf_counter()
        if now-last >= 6:
            rows = bridge.samples[name]
            lat = summary([row["wall_ms"] for row in rows])
            live.emit("PROGRESS", f"{i+1}/{count}; {(i+1)/(now-start):.1f} req/s; "
                                  f"P50={lat['p50']:.3f} ms; errors={bridge.errors}")
            last = now
    return stats(bridge, live, name, time.perf_counter()-start)


def stats(bridge, live, name, seconds):
    rows = bridge.samples[name]
    wall = summary([row["wall_ms"] for row in rows])
    parts = defaultdict(list)
    for row in rows:
        for key, value in (row["profile"] or {}).items():
            if value >= 0 or key == "io_unattributed_ms":
                parts[key].append(value)
    result = dict(wall_ms=wall, seconds=seconds, requests_s=len(rows)/seconds,
                  physics_s=sum(row["actual_ticks"] for row in rows)/seconds,
                  parts={key: summary(values) for key, values in parts.items()})
    live.emit("RESULT", f"n={wall['n']} P50={wall['p50']:.3f} P95={wall['p95']:.3f} "
                        f"P99={wall['p99']:.3f} ms; {result['requests_s']:.1f} req/s; "
                        f"{result['physics_s']:.1f} ticks/s", **result)
    return result


def micro(bridge, live, n):
    results = {}

    def run(name, count, operation):
        results[name] = phase(bridge, live, name, count, operation)

    def reset(room):
        bridge.load_room(room)
        return bridge.reset(seed=42)

    rooms = ("LAB_FLAT_01", "LAB_GAP_01")
    run("cold_reset", 1, lambda _: reset(rooms[0]))
    run("warmup", 32, lambda _: bridge.step(ticks=2))
    if bridge.profiling:
        for op in ("ping", "main_ping"):
            run(op, n, lambda _, op=op: bridge._request(op))
    run("state", n, lambda _: bridge.status())
    run("terrain", n, lambda _: bridge.terrain())
    bridge.phase = "clock_sync"
    clock = bridge.status()["state"]["game_clock"]
    for ticks in (1, 2, 4, 8, 32, 128):
        def step(_, ticks=ticks):
            nonlocal clock
            reply = bridge.step(ticks=ticks, trace=ticks <= 8)
            assert reply["actual_ticks"] == ticks == reply["state"]["game_clock"] - clock
            clock += ticks

        run(f"step_{ticks}", n, step)
    run("same_reset", max(20, n//4), lambda _: reset(rooms[0]))
    run("cross_reset", max(20, n//4), lambda i: reset(rooms[(i+1) % 2]))
    return results


def workloads(bridge, live, args):
    import torch
    from experiments.e00.learning import LoggedPPO, policy_action
    from experiments.e00.teacher import attempt, episode, put, read_traces
    from experiments.e00b.cases import DiagnosticEnvironment
    from experiments.e00b.__main__ import digest

    source = args.source
    checkpoint = source / "checkpoints/bc-best.zip"
    hashes = {p.name: digest(p) for p in sorted((source / "checkpoints").glob("*.zip"))}
    torch.set_num_threads(2)
    model = LoggedPPO.load(checkpoint, device="cpu")
    choose = policy_action(model)
    archived = list(read_traces(source / "test.jsonl.gz"))
    original = json.loads((source / "test_tasks.json").read_text(encoding="utf-8"))
    demos = {trace["task"]["id"]: trace for trace in archived}
    cases = [demos[task["id"]] | {"task": task} for task in original]
    extended = json.loads(args.certified.read_text(encoding="utf-8"))
    class MeasuredEnvironment(DiagnosticEnvironment):
        def step(self, action):
            started = time.perf_counter()
            reply = super().step(action)
            info = reply[-1]
            elapsed = time.perf_counter() - started
            sections["observation_ms"].append(info["observation_s"]*1e3)
            sections["validation_reward_ms"].append((elapsed-info["observation_s"]-info["bridge_s"])*1e3)
            return reply

    env = MeasuredEnvironment(bridge)
    results = {"checkpoint_sha256": hashes}

    for name, cases in (("teacher", cases), ("bc", cases + extended)):
        bridge.phase = name
        live.phase(name, f"episodes={len(cases)}; CPU threads=2; deterministic; SHA-256={hashes[checkpoint.name]}")
        start = last = time.perf_counter()
        wins = ticks = decisions = 0
        sections = defaultdict(list)
        with gzip.open(args.out / f"{name}.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as handle:
            for i, case in enumerate(cases, 1):
                began = time.perf_counter()
                task = case["task"]
                env.reference = case
                env.on_reset_mismatch = lambda retry, changed, _: live.emit(
                    "RESET_RETRY", f"{task['id']} attempt={retry} fields={changed}")
                live.operation = f"episode {i}/{len(cases)} {task['id']}"

                def timed_choose(obs, state, index):
                    started = time.perf_counter()
                    decision = choose(obs, state, index)
                    sections["inference_ms"].append((time.perf_counter()-started)*1e3)
                    return decision

                trial = (episode(env, task, timed_choose) if name == "bc"
                         else attempt(env, task, case["variant"]))
                wins += trial["success"]
                ticks += trial["ticks"]
                decisions += trial["decisions"] + len(env.prefix_frames)//2
                sections["episode_ms"].append((time.perf_counter()-began)*1e3)
                put(handle, trial | dict(prefix_frames=env.prefix_frames, spawn_state=env.spawn_state))
                now = time.perf_counter()
                if now-last >= 6:
                    p50 = summary([r["wall_ms"] for r in bridge.samples[name] if r["op"] == "step"])["p50"]
                    live.emit("PROGRESS", f"{i}/{len(cases)}; success={wins}; {decisions/(now-start):.1f} "
                                          f"decisions/s; STEP P50={p50:.3f} ms; errors={bridge.errors}")
                    last = now
        seconds = time.perf_counter()-start
        results[name] = dict(stats(bridge, live, name, seconds), wins=wins, episodes=len(cases),
                             decisions_s=decisions/seconds, episodes_s=len(cases)/seconds,
                             measured={key: summary(values) for key, values in sections.items()})
        (args.out / f"{name}-workload-timings.json").write_text(json.dumps(sections), encoding="utf-8")
        live.emit("EPISODES", f"{wins}/{len(cases)}; {seconds:.2f}s; {decisions/seconds:.1f} decisions/s")
    assert hashes == {p.name: digest(p) for p in sorted((source / "checkpoints").glob("*.zip"))}
    return results


def inference(bridge, live, args):
    import numpy as np
    import torch
    from experiments.e00.environment import Environment
    from experiments.e00.learning import LoggedPPO
    from experiments.e00b.__main__ import digest

    checkpoint = args.source / "checkpoints/bc-best.zip"
    before = digest(checkpoint)
    tasks = json.loads((args.source / "test_tasks.json").read_text(encoding="utf-8"))
    env = Environment(bridge)
    obs, _ = env.reset(options={"task": tasks[0]})
    torch.set_num_threads(2)
    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    results = dict(torch=torch.__version__, devices=devices, task=tasks[0]["id"], checkpoint_sha256=before)

    def measure(name, count, warmup, batch, operation):
        live.phase(name, f"batch={batch}; warmup={warmup}; samples={count}")
        values = []
        for i in range(warmup + count):
            began = time.perf_counter()
            operation()
            if i >= warmup:
                values.append((time.perf_counter()-began)*1e3)
        results[name] = summary(values) | {
            "observations_s": 1e3*batch/statistics.mean(values), "samples_ms": values,
        }
        live.emit("RESULT", f"P50={results[name]['p50']:.3f} ms; P95={results[name]['p95']:.3f} ms",
                  **results[name])

    for device in devices:
        model = LoggedPPO.load(checkpoint, device=device)
        for batch in (1, 32, 256):
            inputs = obs if batch == 1 else {
                key: np.repeat(value[None], batch, axis=0) for key, value in obs.items()
            }
            measure(f"inference_{device}_{batch}", 120, 20, batch,
                    lambda: model.predict(inputs, deterministic=True))

        # Estimate update cost with a fixed batch and Adam on scratch tensors.
        # The checkpoint policy supplies the forward/backward only and is never updated.
        tensors, _ = model.policy.obs_to_tensor(inputs)
        actions = torch.full((batch,), 8, device=device, dtype=torch.long)
        parameters = tuple(model.policy.parameters())
        scratch = [torch.nn.Parameter(torch.zeros_like(param)) for param in parameters]
        optimizer = torch.optim.Adam(scratch, lr=3e-4, eps=1e-5)

        def update():
            values, log_prob, entropy = model.policy.evaluate_actions(tensors, actions)
            loss = -log_prob.mean() + 0.5*values.square().mean() - 0.01*entropy.mean()
            gradients = torch.autograd.grad(loss, parameters)
            for buffer, gradient in zip(scratch, gradients, strict=True):
                buffer.grad = gradient
            optimizer.step()
            if device == "cuda":
                torch.cuda.synchronize()

        measure(f"update_cost_{device}_{batch}", 40, 10, batch, update)
    assert before == digest(checkpoint)
    return results


def soak(bridge, live, args):
    import psutil

    pid = json.loads(args.endpoint.read_text(encoding="utf-8"))["pid"]
    game, client = psutil.Process(pid), psutil.Process()
    stop = threading.Event()
    gpu, process_gpu = [], []
    threads = [
        threading.Thread(target=sample_gpu, args=(stop, gpu), daemon=True),
        threading.Thread(target=sample_process_gpu, args=(pid, stop, process_gpu), daemon=True),
    ]
    for thread in threads:
        thread.start()
    bridge.phase = "soak"
    live.phase("soak", f"{args.seconds}s; 24 STEP-2 per reset; cross-room every 10 episodes; seed=42")
    start = last = time.perf_counter()
    resets = ticks = decisions = 0
    last_decisions = last_row = 0
    resources = []
    reference = {}
    game.cpu_percent()
    client.cpu_percent()
    try:
        while time.perf_counter()-start < args.seconds:
            room = "LAB_GAP_01" if resets % 10 == 9 else "LAB_FLAT_01"
            bridge.load_room(room)
            state = bridge.reset(seed=42)
            resets += 1
            clock = state["game_clock"]
            trace = [relative_clock(state, clock)]
            for i in range(24):
                reply = bridge.step({"x": 1 if i >= 12 else 0}, ticks=2)
                assert reply["actual_ticks"] == 2
                frames = reply["frames"]
                assert [frame["game_clock"] for frame in frames] == [clock+2*i+1, clock+2*i+2]
                trace.extend(relative_clock(frame, clock) for frame in frames)
                ticks += 2
                decisions += 1
            assert trace == reference.setdefault(room, trace), (room, resets)
            now = time.perf_counter()
            if now-last >= 6:
                step_ms = [r["wall_ms"] for r in bridge.samples["soak"][last_row:] if r["op"] == "step"]
                last_row = len(bridge.samples["soak"])
                resource = dict(seconds=now-start, resets=resets, decisions=decisions, ticks=ticks,
                                decisions_s=(decisions-last_decisions)/(now-last),
                                game_cpu_pct=game.cpu_percent(), python_cpu_pct=client.cpu_percent(),
                                game_rss=game.memory_info().rss, python_rss=client.memory_info().rss,
                                game_private=game.memory_info().private, gpu=gpu[-1:],
                                process_gpu=process_gpu[-1:])
                resources.append(resource)
                live.emit("PROGRESS", f"reset={resets}; decisions={decisions}; "
                                      f"{resource['decisions_s']:.1f} decisions/s (window); "
                                      f"STEP P50={statistics.median(step_ms):.3f} ms; errors={bridge.errors}",
                          **resource)
                last = now
                last_decisions = decisions
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    elapsed = time.perf_counter()-start
    return dict(stats(bridge, live, "soak", elapsed), resets=resets, decisions=decisions,
                decisions_s=decisions/elapsed, ticks=ticks, errors=bridge.errors,
                resources=resources, gpu=gpu, process_gpu=process_gpu)


def reset_checks(bridge, live, args):
    from experiments.e00.environment import NEUTRAL, Environment
    from experiments.e00.teacher import episode

    bridge.phase = "reset_checks"
    live.phase("reset_checks", "same-room moving player, shallow pit, and cross-room character/items")

    def open_room(room, **options):
        bridge.load_room(room)
        return bridge.reset(**options)

    def replay():
        state = open_room("LAB_GAP_01", spawn=(29, 4), seed=42)
        origin = state["game_clock"]
        trace = [relative_clock(state, origin)]
        events = []
        for action, count in (({}, 20), ({"x": 1}, 80), ({"x": 1, "jump": True}, 12)):
            result = bridge.step(action, ticks=count)
            assert result["actual_ticks"] == count and result["termination"] == "tick_limit"
            trace.extend(relative_clock(frame, origin) for frame in result["frames"])
            events.extend(result["events"])
        assert [frame["game_clock"] for frame in trace] == list(range(len(trace)))
        assert min(frame["chunks"][1]["position"]["y"] for frame in trace) < 65, "Did not fall into the pit"
        return dict(frames=trace, events=events)

    start = time.perf_counter()
    reference = replay()
    for i in range(4):
        # Different seed and nonzero velocity, with the same loaded geometry.
        open_room("LAB_GAP_01", spawn=(20, 4), seed=-i-1)
        running = bridge.step({"x": -1}, ticks=30)["state"]
        assert running["chunks"][0]["velocity"]["x"] < -1
        assert replay() == reference
        # Verify the next reset after an episode ending in native shallow-pit contact.
        assert replay() == reference
        open_room("LAB_FLAT_01", character="Monk", items=("spear", "rock"), seed=i)
        bridge.step(ticks=40)
        thrown = bridge.step({"throw": True}, ticks=4)
        assert any(event["type"] == "thrown" for event in thrown["events"])
        assert replay() == reference
        live.emit("PROGRESS", f"{i+1}/4 reset cycles; 3 paired traces per cycle; errors={bridge.errors}")
    tasks = json.loads((args.source / "test_tasks.json").read_text(encoding="utf-8"))
    task = next(task for task in tasks if task["course"] == "T01")
    env = Environment(bridge)
    choose = lambda *_: NEUTRAL
    first, second = (episode(env, task, choose) for _ in range(2))
    assert first["end"] == second["end"] == "TIMEOUT"
    for key in ("initial", "frames"):
        seq_a, seq_b = first[key], second[key]
        if key == "initial":
            seq_a, seq_b = [seq_a], [seq_b]
        assert all(relative_clock(a, first["initial"]["game_clock"]) ==
                   relative_clock(b, second["initial"]["game_clock"])
                   for a, b in zip(seq_a, seq_b, strict=True))
    live.emit("TIMEOUT", f"Two neutral {task['id']} episodes reach {first['ticks']} ticks with identical traces.")
    return dict(stats(bridge, live, "reset_checks", time.perf_counter()-start), trace=reference,
                timeout=first, pairs=13)


def relative_clock(state, origin):
    return state | {"game_clock": state["game_clock"] - origin}


def compare_runs(before, after):
    from experiments.e00.teacher import read_traces

    def load(path, stage):
        return json.loads((path / f"{stage}.json").read_text(encoding="utf-8"))

    old, new = (load(path, "workloads") for path in (before, after))
    assert old["checkpoint_sha256"] == new["checkpoint_sha256"], "Checkpoint hashes changed between runs"
    result = {}
    for stage in ("teacher", "bc"):
        episodes = ticks = 0
        paths = (before / f"{stage}.jsonl.gz", after / f"{stage}.jsonl.gz")
        for first, second in zip(*(read_traces(path) for path in paths), strict=True):
            for field in ("task", "terrain_hash", "actions", "success", "end", "success_tick",
                          "ticks", "decisions", "raw_reward", "shaping_reward"):
                assert first[field] == second[field], (stage, first["task"]["id"], field)
            start_a, start_b = first["spawn_state"]["game_clock"], second["spawn_state"]["game_clock"]
            for key in ("spawn_state", "initial", "prefix_frames", "frames"):
                seq_a, seq_b = first[key], second[key]
                if isinstance(seq_a, dict):
                    seq_a, seq_b = [seq_a], [seq_b]
                for a, b in zip(seq_a, seq_b, strict=True):
                    assert relative_clock(a, start_a) == relative_clock(b, start_b), (
                        stage, first["task"]["id"], key, a["tick"],
                        [k for k in a if a[k] != b[k] and k != "game_clock"])
            episodes += 1
            ticks += len(first["frames"]) + len(first["prefix_frames"])
        result[stage] = dict(episodes=episodes, identical_frames=ticks)
    resets_a, resets_b = (load(path, "reset_checks") for path in (before, after))
    assert resets_a["trace"] == resets_b["trace"], "Reset check trace changed between runs"
    timeout_a, timeout_b = (checks["timeout"] for checks in (resets_a, resets_b))
    for field in ("task", "end", "ticks", "decisions", "shaping_reward", "actions"):
        assert timeout_a[field] == timeout_b[field], ("timeout", field)
    assert all(relative_clock(a, timeout_a["initial"]["game_clock"]) ==
               relative_clock(b, timeout_b["initial"]["game_clock"])
               for a, b in zip([timeout_a["initial"], *timeout_a["frames"]],
                               [timeout_b["initial"], *timeout_b["frames"]], strict=True))
    result["reset_checks"] = dict(pairs_per_build=resets_b["pairs"],
                                  identical_pit_frames=len(resets_b["trace"]["frames"]),
                                  identical_timeout_frames=len(timeout_b["frames"]) + 1)
    (after / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


def main(*, recorder=None, extra_stages=None):
    extra_stages = extra_stages or {}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("micro", "workloads", "inference", "soak", "reset_checks", "compare", *extra_stages))
    parser.add_argument("--endpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--source", type=Path, default=Path("outputs/e00/e00-first"))
    parser.add_argument("--certified", type=Path, default=Path("outputs/e00b/diagnostic/certified.json"))
    args = parser.parse_args()
    if args.samples < 1 or args.seconds <= 0:
        parser.error("--samples and --seconds must be positive")
    if args.stage == "compare":
        if not args.before:
            parser.error("compare requires --before")
        compare_runs(args.before, args.out)
        return
    if not args.endpoint:
        parser.error("live stages require --endpoint")
    args.out.mkdir(parents=True, exist_ok=True)
    live = Live(args.out, heartbeat_s=8)
    live.phase(args.stage, f"endpoint={args.endpoint}; profiling={args.profile}; PID={os.getpid()}")
    try:
        with (args.out / f"{args.stage}-requests.jsonl").open("w", encoding="utf-8", buffering=1) as raw:
            client = (recorder(args.endpoint, raw, args.profile, live) if recorder
                      else TimedBridge(args.endpoint, raw, args.profile))
            with client as bridge:
                bridge.set_mode("training")
                if args.stage in extra_stages:
                    result = extra_stages[args.stage](bridge, live, args)
                elif args.stage == "micro":
                    result = micro(bridge, live, args.samples)
                elif args.stage == "workloads":
                    result = workloads(bridge, live, args)
                elif args.stage == "inference":
                    result = inference(bridge, live, args)
                elif args.stage == "soak":
                    result = soak(bridge, live, args)
                else:
                    result = reset_checks(bridge, live, args)
        (args.out / f"{args.stage}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    finally:
        live.close()


if __name__ == "__main__":
    main()
