"""Measure the live bridge and compare physical trajectories across modes."""
import argparse
from datetime import datetime, timezone
import json
import os
import statistics
import subprocess
import threading
import time
from pathlib import Path

from experiments.run import save_json
from simulator.bridge import RainWorldEnvironment

MODES = ("debug", "fast", "training")


def process_metrics(pid):
    command = (f"$p=Get-Process -Id {int(pid)} -ErrorAction Stop; "
               "ConvertTo-Json -Compress @($p.CPU,$p.WorkingSet64,$p.PrivateMemorySize64)")
    try:
        output = subprocess.check_output(["powershell", "-NoProfile", "-Command", command],
                                         text=True, stderr=subprocess.DEVNULL, timeout=5)
        return json.loads(output)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def sample_gpu(stop, samples):
    while not stop.is_set():
        try:
            output = subprocess.check_output([
                "nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ], text=True, stderr=subprocess.DEVNULL, timeout=3)
            samples.append([int(value.strip()) for value in output.strip().splitlines()[0].split(",")])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return
        stop.wait(0.6)


def sample_process_gpu(pid, stop, samples):
    name = f"pid_{int(pid)}_"
    script = (
        f"$mask = '{name}*'; "
        "$eng = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine -ErrorAction Stop"
        " | Where-Object Name -like $mask; "
        "$mem = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -ErrorAction Stop"
        " | Where-Object Name -like $mask; "
        "$util = ($eng | Where-Object Name -match 'engtype_3D$'"
        " | Measure-Object UtilizationPercentage -Maximum).Maximum; "
        "$usage = ($mem | Measure-Object DedicatedUsage -Sum).Sum; "
        "ConvertTo-Json -Compress @($util,$usage)"
    )
    while not stop.is_set():
        try:
            output = subprocess.check_output(["powershell", "-NoProfile", "-Command", script],
                                             text=True, stderr=subprocess.DEVNULL, timeout=5)
            util, memory = json.loads(output)
            if util is not None and memory is not None:
                samples.append((util, memory / 2**20))
        except (OSError, subprocess.SubprocessError, ValueError):
            return
        stop.wait(0.5)

def physical_state(frame):
    return {field: frame[field] for field in (
        "chunks", "body_mode", "animation", "facing", "input", "held", "thrown",
        "can_jump", "can_wall_jump", "want_to_jump", "charge", "wall_slide", "jump_boost",
    )}


def checked_trace(env, room, sequence, *, items=(), spawn="start", repeat=False):
    traces, summary = {}, {}
    for mode in (*MODES, "debug") if repeat else MODES:
        env.set_mode(mode)
        env.load_room(room)
        initial = env.reset(seed=42, items=items, spawn=spawn)
        frames = [initial]
        events = []
        for action, ticks in sequence:
            before = env.status()["state"]
            result = env.step(action, ticks)
            after = env.status()["state"]
            assert result["actual_ticks"] == ticks == after["tick"] - before["tick"]
            assert result["actual_ticks"] == after["game_clock"] - before["game_clock"]
            expected = range(before["tick"] + 1, after["tick"] + 1)
            assert [sample["tick"] for sample in result["frames"]] == list(expected)
            assert all(sample["requested"] == result["frames"][0]["requested"] for sample in result["frames"])
            frames.extend(result["frames"])
            events.extend(result["events"])
        state = env.status()["state"]
        time.sleep(0.2)
        assert env.status()["state"]["game_clock"] == state["game_clock"]
        key = mode if mode not in traces else "debug_repeat"
        traces[key] = frames
        summary[key] = {
            "ticks": frames[-1]["tick"], "reset_ms": env.last_reset_ms,
            "room_load_ms": env.last_room_load_ms,
            "start_x": frames[0]["chunks"][0]["position"]["x"],
            "end_x": frames[-1]["chunks"][0]["position"]["x"],
            "peak_y": max(s["chunks"][0]["position"]["y"] for s in frames),
            "jump_pressed_ticks": [s["tick"] for s in frames if s["input"]["jump"]],
            "throws": [[s["tick"], s["thrown"]] for s in frames if s["thrown"]],
            "events": events,
        }
    reference = traces["debug"]
    for key, frames in traces.items():
        summary[key]["exact_physics_matches"] = sum(
            physical_state(a) == physical_state(b) for a, b in zip(reference, frames))
        if summary[key]["exact_physics_matches"] != len(reference):
            raise AssertionError(f"{room} {key}: trajectory diverged from Debug")
        for field in ("position", "velocity"):
            summary[key][f"max_abs_{field}_delta"] = max(
                abs(c[field][axis] - d[field][axis]) for a, b in zip(reference, frames)
                for c, d in zip(a["chunks"], b["chunks"]) for axis in ("x", "y"))
    return summary, traces


def consistency(env):
    result, traces = checked_trace(
        env, "LAB_FLAT_01",
        [({}, 50), ({"x": 1, "jump": True}, 8), ({"x": 1}, 12),
         ({"x": 1, "throw": True}, 1), ({"x": 1, "throw": True}, 3), ({"x": 1}, 35), ({}, 12)],
        items=("spear", "rock"), repeat=True,
    )
    for mode, frames in traces.items():
        assert result[mode]["jump_pressed_ticks"] == list(range(51, 59))
        assert result[mode]["throws"] == [[71, "Spear"]], result[mode]["throws"]
        assert frames[74]["input"]["throw_item"] and not frames[75]["input"]["throw_item"]
        assert result[mode]["end_x"] - result[mode]["start_x"] > 100
        rise = max(s["chunks"][0]["position"]["y"] for s in frames[51:70]) - frames[50]["chunks"][0]["position"]["y"]
        assert rise > 20
        result[mode]["jump_rise_units"] = rise
    return result


def additional_controls(env):
    env.set_mode("training")
    env.load_room("LAB_FLAT_01")
    characters = {}
    for name, expected in (("Survivor", "White"), ("Monk", "Yellow"), ("Hunter", "Red")):
        state = env.reset(character=name, items=("rock",), spawn=(12, 4), seed=42)
        assert state["character"] == expected and state["held"] == ["Rock", ""]
        assert int(state["chunks"][0]["position"]["x"] // 20) == 12
        characters[name] = {k: state[k] for k in ("character", "run_speed_factor", "pole_climb_factor", "throwing_skill")}
    env.reset(items=("rock",), seed=42)
    env.step({}, 50, trace=False)
    down_only = env.step({"y": -1}, 8, trace=False)
    dropped = env.step({"y": -1, "grab": True}, 6)
    assert down_only["state"]["held"] == ["Rock", ""] and dropped["state"]["held"] == ["", ""]
    assert all(s["input"]["grab"] and s["input"]["y"] == -1 for s in dropped["frames"])
    env.reset(items=("rock",), seed=42)
    env.step({}, 50, trace=False)
    thrown = env.step({"throw": True}, 8, trace=False)
    assert thrown["frames"] is None and [event["value"] for event in thrown["events"]] == ["Rock"]
    long_step = env.step({}, 4096, trace=True)
    assert long_step["actual_ticks"] == len(long_step["frames"]) == 4096
    before = env.status()["state"]["tick"]
    env.resume()
    time.sleep(0.2)
    after = env.pause()["state"]["tick"]
    time.sleep(0.2)
    assert after > before and env.status()["state"]["tick"] == after
    return {"characters": characters, "down_ticks_before_grab": 8, "grab_ticks": 6,
            "held_before_grab": down_only["state"]["held"], "held_after_grab": dropped["state"]["held"],
            "resume_tick_delta": after - before, "max_traced_batch": long_step["actual_ticks"],
            "untraced_throw_events": thrown["events"]}


def terrain_consistency(env):
    layouts = {
        "LAB_GAP_01": ((25, 4), [({}, 15), ({"x": 1}, 15), ({"x": 1, "jump": True}, 16), ({"x": 1}, 24)]),
        "LAB_POLES_01": ((21, 4), [({"y": 1}, 48), ({}, 4)]),
        "LAB_GRAVITY_01": ("start", [({}, 42), ({"x": 1, "jump": True}, 12), ({}, 16)]),
    }
    result = {}
    for room, (spawn, sequence) in layouts.items():
        summary, traces = checked_trace(env, room, sequence, spawn=spawn)
        if room == "LAB_POLES_01":
            for mode, frames in traces.items():
                climbing = [s for s in frames if s["animation"] == "ClimbOnBeam"]
                assert climbing and max(s["chunks"][0]["position"]["y"] for s in climbing) > 150
                summary[mode]["climbing_ticks"] = len(climbing)
        result[room] = summary
    return result

def throughput(env, pid, mode, seconds):
    env.set_mode(mode)
    env.load_room("LAB_FLAT_01")
    env.reset(seed=42)
    env.step({}, 10, trace=False)
    before = process_metrics(pid)
    stop = threading.Event()
    samples, process_samples = [], []
    threads = [threading.Thread(target=sample_gpu, args=(stop, samples)),
               threading.Thread(target=sample_process_gpu, args=(pid, stop, process_samples))]
    for thread in threads:
        thread.start()
    started = time.perf_counter()
    last = started
    ticks = frames = draws = rendered = 0
    try:
        while time.perf_counter() - started < seconds:
            # Coarse batches keep bridge wait from dominating the faster modes.
            result = env.step({}, 80 if mode == "debug" else 512, trace=False)
            ticks += result["actual_ticks"]
            frames += result["unity_frames"]
            draws += result["render_calls"]
            rendered += result["render_frames"]
            if result["termination"] != "tick_limit":
                raise RuntimeError(result["termination"])
            now = time.perf_counter()
            if now - last >= 6:
                print(f"{mode}: {ticks} ticks; {ticks/(now-started):.1f} ticks/s; "
                      f"{now-started:.1f}/{seconds:.1f}s; errors=0", flush=True)
                last = now
    finally:
        elapsed = time.perf_counter() - started
        after = process_metrics(pid)
        stop.set()
        for thread in threads:
            thread.join()
    return {
        "elapsed_s": elapsed, "ticks": ticks, "ticks_per_s": ticks / elapsed,
        "unity_frames_per_s": frames / elapsed, "graf_update_calls_per_s": draws / elapsed,
        "unity_render_frames_per_s": rendered / elapsed,
        "process_cpu_pct_of_one_logical_core": (after[0] - before[0]) * 100 / elapsed if before and after else None,
        "process_working_set_mib_end": after[1] / 2**20 if after else None,
        "process_private_mib_end": after[2] / 2**20 if after else None,
        "gpu_adapter_util_pct_median": statistics.median(s[0] for s in samples) if samples else None,
        "gpu_adapter_memory_mib_median": statistics.median(s[1] for s in samples) if samples else None,
        "gpu_samples": len(samples),
        "process_gpu_3d_pct_median": statistics.median(s[0] for s in process_samples) if process_samples else None,
        "process_gpu_dedicated_mib_median": statistics.median(s[1] for s in process_samples) if process_samples else None,
        "process_gpu_samples": len(process_samples),
    }


def room_batch(env):
    rooms = {}
    env.set_mode("debug")
    for layout in ("FLAT", "GAP", "POLES", "SHAFT", "STAIRS", "GRAVITY"):
        requested = f"LAB_{layout}_01"
        env.load_room(requested)
        initial = env.reset(seed=42)
        terrain = env.terrain()
        assert initial["room"] == requested
        assert len(terrain["tiles"]) == terrain["width"] * terrain["height"]
        assert abs(initial["gravity"] - (0.45 if layout == "GRAVITY" else 1.0)) < 1e-6
        # The terrain export encodes vertical beams via bit 3 in the exported map.
        if layout == "POLES":
            assert "I" in terrain["tiles"]
        rooms[requested] = {"reset_ms": env.last_reset_ms, "room_load_ms": env.last_room_load_ms, **{k: terrain[k] for k in ("width", "height")},
                            "gravity": initial["gravity"], "clock_at_reset": initial["game_clock"]}
        print(f"{requested}: reset {env.last_reset_ms:.1f} ms", flush=True)
    return rooms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", type=Path, default=Path("outputs/endpoint.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/benchmark.json"))
    parser.add_argument("--seconds", type=float, default=8)
    args = parser.parse_args()
    print(f"Phase 1 native checks: endpoint={args.endpoint}; six room loads, scripted controls and "
          f"trajectories, 80 STATE requests, {args.seconds:g}s per mode", flush=True)
    pid = json.loads(args.endpoint.read_text(encoding="utf-8"))["pid"]
    with RainWorldEnvironment(args.endpoint) as env:
        result = {"game_version": env.status()["game_version"], "logical_cpus": os.cpu_count(),
                  "timestamp_utc": datetime.now(timezone.utc).isoformat(), "throughput_trace": False}
        result["rooms"] = room_batch(env)
        print("Loaded all six generated rooms.", flush=True)
        result["consistency"] = consistency(env)
        print("Flat room: scripted trajectories agree.", flush=True)
        result["additional_controls"] = additional_controls(env)
        print("Additional controls passed.", flush=True)
        result["terrain_consistency"] = terrain_consistency(env)
        print("Completed scripted tick and trajectory comparisons.", flush=True)
        latency = []
        for _ in range(80):
            begin = time.perf_counter()
            env.status()
            latency.append((time.perf_counter() - begin) * 1000)
        result["status_round_trip_ms"] = {"median": statistics.median(latency),
                                          "p95": statistics.quantiles(latency, n=20, method="inclusive")[-1]}
        result["throughput"] = {}
        for mode in MODES:
            print(f"{mode}: starting {args.seconds:g}s throughput window", flush=True)
            result["throughput"][mode] = throughput(env, pid, mode, args.seconds)
            print(f"{mode}: {result['throughput'][mode]['ticks_per_s']:.1f} ticks/s", flush=True)
        save_json(args.output, result)


if __name__ == "__main__":
    main()
