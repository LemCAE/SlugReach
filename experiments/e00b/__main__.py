"""Run the E00-B diagnostics against existing policy checkpoints."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import time
import traceback

from simulator.bridge import RainWorldEnvironment
from experiments.e00.live import Live
from experiments.e00.teacher import dump, episode, put, read_traces
from .cases import SEED, TIMINGS, DiagnosticEnvironment, DiagnosticTeacher, build, opening_differences

MODELS = ("bc-best", "ppo-best", "ppo-final")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def certify(env, tasks, out, live):
    live.phase("E00-B CERTIFY", f"{len(tasks)} conditions; up to {len(TIMINGS)} native-input candidates each")
    started = time.monotonic()
    succeeded = attempts = 0
    result = []
    with ((out / "certification.jsonl").open("w", encoding="utf-8") as audit,
          gzip.open(out / "teacher-attempts.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as traces):
        for i, task in enumerate(tasks, 1):
            # Search ordinary jumps first, then legal charged pounces, in a fixed order.
            for variant in range(len(TIMINGS)):
                live.operation = f"{i}/{len(tasks)} {task['id']} native timing {variant}"
                trace = episode(env, task, DiagnosticTeacher(task, variant))
                trace.update(timing=variant, prefix_frames=env.prefix_frames, spawn_state=env.spawn_state)
                put(traces, trace)
                put(audit, {k: v for k, v in trace.items() if k not in ("frames", "prefix_frames", "actions")})
                attempts += 1
                if trace["success"]:
                    break
            if trace["success"]:
                succeeded += 1
            result.append(dict(task=task, certified=trace["success"],
                               timing=variant if trace["success"] else 0, initial=trace["initial"],
                               prefix_frames=env.prefix_frames, terrain_hash=trace["terrain_hash"]))
            live.emit("CONDITION", f"{i}/{len(tasks)} {task['id']} | "
                      f"{'confirmed' if trace['success'] else 'unconfirmed'} | "
                      f"attempts={variant+1} total={attempts} | confirmed={succeeded}/{i}",
                      step=i, scalars={"certification/confirmed": succeeded,
                                       "certification/attempts": attempts})
    dump(out / "certified.json", result)
    live.emit("COMPLETE", f"confirmed={succeeded}/{len(tasks)} in {attempts} attempts and "
              f"{time.monotonic()-started:.1f}s")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def episode_seed(task, rep):
    data = f"{SEED}:{task['id']}:{rep}".encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:4], "big")


def result_key(row):
    return row["task"]["id"], row["controller"], row["mode"], row["rep"]


def completed_rows(path):
    if not path.exists():
        return {}
    with path.open("rb+") as handle:
        data = handle.read()
        end = data.rfind(b"\n") + 1
        if end < len(data):
            handle.truncate(end)
    rows = [json.loads(line) for line in data[:end].splitlines()]
    completed = {result_key(row): row for row in rows}
    if len(completed) != len(rows):
        raise RuntimeError("Duplicate episode keys in the existing evaluation")
    return completed


def evaluate(env, args, game, live):
    import torch
    from experiments.e00.learning import LoggedPPO, policy_action

    live.phase("E00-B LOAD", "CPU inference from the three E00 checkpoints")
    torch.set_num_threads(2)
    paths = {name: args.source / "checkpoints" / (name + ".zip") for name in MODELS}
    hashes = {name: digest(path) for name, path in paths.items()}
    models = {name: LoggedPPO.load(path, device="cpu") for name, path in paths.items()}
    choices = {(name, match): policy_action(model, deterministic=match == "det")
               for name, model in models.items() for match in ("det", "sample")}
    source_cases = read(args.source / "test_tasks.json")
    source_order = [task["id"] for task in source_cases]
    source_demo = {trace["task"]["id"]: trace for trace in read_traces(args.source / "test.jsonl.gz")}
    source_stats = {}
    for name in ("teacher", *MODELS):
        file = args.source / "test" / (name + ".jsonl")
        lines = [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]
        if [line["task"]["id"] for line in lines] != source_order:
            raise RuntimeError(f"Archived baseline order differs for {name}")
        source_stats[name] = lines
    if set(source_order) != source_demo.keys():
        raise RuntimeError("Archived baseline demonstrations differ from the test manifest")
    cases = read(args.out / "certified.json")
    if game != read(args.out / "certification-config.json")["game"]:
        raise RuntimeError("Game version changed after certification")
    if game != read(args.source / "config.json")["game"]:
        raise RuntimeError("Original and diagnostic game versions differ")
    config = dict(game=game, seed=SEED, checkpoints=hashes, stochastic_reps=args.stochastic_reps,
                  certified_hash=digest(args.out / "certified.json"),
                  original_manifest=digest(args.source / "test_tasks.json"),
                  original_demonstrations=digest(args.source / "test.jsonl.gz"),
                  original_reps=1, original_deterministic="archived E00 tests",
                  source_hashes={name: digest(args.source / "test" / (name + ".jsonl"))
                                 for name in ("teacher", *MODELS)})
    config_path = args.out / "evaluation-config.json"
    if args.resume and config_path.exists() and read(config_path) != config:
        raise RuntimeError("Cannot resume with different cases, game version, or checkpoints")
    dump(config_path, config)
    results_path = args.out / "results.jsonl"
    completed = completed_rows(results_path)
    trace_number = 1 + len(list(args.out.glob("traces-*.jsonl.gz")))
    trace_path = args.out / f"traces-{trace_number:03}.jsonl.gz"
    live.phase("E00-B EVALUATE", f"{len(cases)} new conditions, then {len(source_cases)} original; "
               f"new stochastic repeats={args.stochastic_reps}; original=1; "
               f"previous live results={sum(r['source']=='live' for r in completed.values())}")
    totals = Counter()
    rows = list(completed.values())
    for row in rows:
        key = (row["task"]["group"], row["controller"], row["mode"])
        totals[key + ("n",)] += 1
        totals[key + ("success",)] += int(row["success"])
    count = sum(row["source"] == "live" for row in rows)
    goal = len(cases)*(1+len(MODELS)*(1+args.stochastic_reps)) + len(source_cases)*len(MODELS)
    with (results_path.open("a", encoding="utf-8") as results,
          gzip.open(trace_path, "wt", encoding="utf-8", compresslevel=3) as traces):
        def record(trace, name, mode, rep, certified, source):
            task = trace["task"]
            episode_key = (task["id"], name, mode, rep)
            if episode_key in completed:
                return
            key = (task["group"], name, mode)
            totals[key + ("n",)] += 1
            totals[key + ("success",)] += int(trace["success"])
            brief = {k: v for k, v in trace.items() if k not in ("frames", "actions", "prefix_frames")}
            brief.update(controller=name, mode=mode, rep=rep, certified=certified, source=source,
                         evaluation_ticks=trace["ticks"] - trace["initial"]["tick"])
            if source == "live":
                put(traces, trace | {k: brief[k] for k in ("controller", "mode", "rep", "certified")})
            put(results, brief)
            completed[episode_key] = brief
            rows.append(brief)

        def run(case, name, mode, rep, choose):
            nonlocal count
            task = case["task"]
            prior = completed.get((task["id"], name, mode, rep))
            if prior is not None:
                return prior["success"]
            live.operation = f"{count+1}/{goal} {task['id']} {name} {mode} {rep}"
            if mode == "sample":
                torch.manual_seed(episode_seed(task, rep))
            env.reference = case
            env.on_reset_mismatch = lambda attempt, changed, values: live.emit(
                "RESET_RETRY", f"{live.operation}; attempt={attempt}; differing fields={changed}",
                attempt=attempt, changed=changed, values=values)
            trial = episode(env, task, choose)
            changes, clock_offset = opening_differences(trial["initial"], env.prefix_frames, case)
            if changes or trial["terrain_hash"] != case["terrain_hash"]:
                raise RuntimeError(f"Initial state or terrain diverged: {live.operation}")
            trial.update(prefix_frames=env.prefix_frames, spawn_state=env.spawn_state,
                         game_clock_offset=clock_offset)
            record(trial, name, mode, rep, case["certified"], "live")
            count += 1
            if time.monotonic()-live.last > 6:
                key = (task["group"], name, mode)
                ratio = totals[key + ("success",)] / totals[key + ("n",)]
                live.emit("PROGRESS", f"{count}/{goal} {task['id']} {name} {mode}; "
                          f"group success={totals[key + ('success',)]}/{totals[key + ('n',)]}",
                          step=count, scalars={"diagnostic/live_episodes": count,
                                               f"diagnostic/{'/'.join(key)}/success_rate": ratio})
            return trial["success"]

        for case in cases:
            task = case["task"]
            if run(case, "teacher", "det", 0, DiagnosticTeacher(task, case["timing"])) != case["certified"]:
                raise RuntimeError(f"Teacher result changed on repeat: {task['id']}")
            for name in MODELS:
                run(case, name, "det", 0, choices[name, "det"])
                for rep in range(1, args.stochastic_reps+1):
                    run(case, name, "sample", rep, choices[name, "sample"])
        live.emit("SECTION", f"finished new conditions at {count}/{goal}; checking original conditions")
        for i, original in enumerate(source_cases):
            task = original | {"group": "original", "level": original["course"]}
            reference = source_demo[task["id"]]
            case = dict(task=task, certified=True, initial=reference["initial"],
                        terrain_hash=reference["terrain_hash"])
            for name, lines in source_stats.items():
                archived = lines[i]
                if archived["terrain_hash"] != case["terrain_hash"]:
                    raise RuntimeError(f"Archived terrain differs: {task['id']}")
                record(archived | dict(task=task, initial=case["initial"]), name, "det", 0, True, "E00")
            for name in MODELS:
                run(case, name, "sample", 1, choices[name, "sample"])

    index = {}
    for row in rows:
        task = row["task"]
        for qualified in ("all", "confirmed") if row["certified"] else ("all",):
            key = "/".join((task["group"], row["controller"], row["mode"], qualified))
            cell = index.setdefault(key, {"success": 0, "n": 0})
            cell["success"] += int(row["success"])
            cell["n"] += 1
    dump(args.out / "summary.json", index)
    if count != goal or len(rows) != goal + len(source_cases)*(1+len(MODELS)):
        raise RuntimeError("Unexpected number of live or archived episode results")
    if hashes != {name: digest(path) for name, path in paths.items()}:
        raise RuntimeError("A source checkpoint changed during evaluation")
    live.emit("COMPLETE", f"live={count}/{goal}; compared={len(rows)}; checkpoint hashes verified")


def get_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("certify", "evaluate"))
    parser.add_argument("--out", type=Path, default=Path("outputs/e00b/diagnostic"))
    parser.add_argument("--source", type=Path, default=Path("outputs/e00/e00-first"))
    parser.add_argument("--endpoint", type=Path, default=Path("outputs/e00b/endpoint.json"))
    parser.add_argument("--rooms", type=Path, default=Path("outputs/rooms"))
    parser.add_argument("--stochastic-reps", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.stochastic_reps < 1:
        parser.error("--stochastic-reps must be at least 1")
    return args


def main():
    args = get_args()
    if args.stage == "certify":
        args.out.mkdir(parents=True, exist_ok=False)
    elif (args.out / "results.jsonl").exists() and not args.resume:
        raise SystemExit("This output already contains an evaluation. Pass --resume to continue it.")
    live = Live(args.out)
    try:
        live.enable_tensorboard()
        with RainWorldEnvironment(args.endpoint) as bridge:
            game = bridge.status()["game_version"]
            bridge.set_mode("training")
            env = DiagnosticEnvironment(bridge)
            if args.stage == "certify":
                tasks = build(args.rooms)
                dump(args.out / "manifest.json", tasks)
                dump(args.out / "certification-config.json", dict(game=game, timings=TIMINGS))
                certify(env, tasks, args.out, live)
            else:
                evaluate(env, args, game, live)
    except BaseException:
        live.emit("ERROR", traceback.format_exc())
        raise
    finally:
        live.close()


if __name__ == "__main__":
    main()
