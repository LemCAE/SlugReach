"""Isolated Phase 3 runs with scoped input identity and read-only result reuse."""

import json
import os
import platform
import re
import subprocess
import sys
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from experiments.records import jsonl, read_json
from tools.research_assets import safe_name, snapshot, verify_files

BASE = Path("outputs/research")
RUNS = BASE / "runs"
PHASE3 = Path("outputs/phase3")
PHASE2 = Path("outputs/phase2")
ROOMS = Path("outputs/rooms")
PACKAGES = ("torch", "numpy", "scipy", "gymnasium", "matplotlib")
LIVE = {"main": ("game", 27857), "water": ("game-water", 27858)}
CODE_DIRS = ("experiments/e00", "experiments/phase2", "experiments/phase3",
             "experiments/potential_field", "environments/generators", "simulator/bridge")


def packages():
    result = {}
    for name in PACKAGES:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def endpoint(runtime):
    return BASE / ("live-" + runtime) / "endpoint.json"


def runtime_files(runtime):
    root = Path("outputs") / LIVE[runtime][0]
    data = root / "RainWorld_Data"
    stream = data / "StreamingAssets"
    enabled = stream / "enabledMods.txt"
    if enabled.read_text(encoding="utf-8-sig").split() != ["slugreach"]:
        raise ValueError(f"Managed native runs require the SlugReach-only runtime: {enabled}")
    return [
        root / "RainWorld.exe", root / "UnityPlayer.dll", root / "doorstop_config.ini",
        root / "winhttp.dll", stream / "GameVersion.txt", enabled,
        data / "globalgamemanagers",
        data / "resources.assets",
        stream / "mods/slugreach/plugins/SlugReach.dll", stream / "mods/slugreach/modinfo.json",
        *(data / "Managed").glob("*.dll"),
        *(root / "BepInEx/config").glob("*.cfg"),
        *(p for folder in ("core", "plugins", "patchers", "monomod")
          for p in (root / "BepInEx" / folder).rglob("*.dll")),
    ]


def group_inputs(group):
    from experiments.phase2.native import read

    folder = PHASE3 / safe_name(group)
    paths = sorted(folder.glob("*.json.gz"))
    index = folder / "index.jsonl"
    if not paths or not index.is_file():
        raise ValueError(f"Missing indexed data: {folder}. See docs/phase3_reproduce.md")
    cases = [row["case"] for row in jsonl(index)]
    if len(cases) != len(paths):
        raise ValueError(f"Index and trajectory counts differ: {folder}")
    for path, case in zip(paths, cases, strict=True):
        if read(path)["case"] != case:
            raise ValueError(f"Index and trajectory cases differ: {path}")
    return [index, *paths], {case["room"] for case in cases}


def fit_checkpoint(name):
    path = RUNS / safe_name(name)
    receipt = read_json(path / "run.json")
    if receipt["state"] != "complete" or receipt["spec"]["operation"] != "fit":
        raise ValueError(f"{name} must be a completed managed fit")
    outputs = path / "artifacts"
    result = verify_files(outputs, {"policy.pt": receipt["artifacts"]["policy.pt"]})
    if result["state"] != "complete":
        raise ValueError(f"Managed model {name}: {result}")
    return outputs / "policy.pt"


def identity(spec):
    operation, args, runtime = spec["operation"], spec["args"], spec["runtime"]
    paths = [Path("experiments/records.py"), Path("tools/research_runs.py"),
             Path("tools/research.py"), Path("tools/research_assets.py")]
    paths.extend(p for name in CODE_DIRS for p in Path(name).glob("*.py"))
    files, rooms = [], set()
    model_path = fit_checkpoint(args["model_from"]) if args.get("model_from") else None
    if operation == "infer":
        rooms.add(args["room"])
        mode = args["mode"]
        if mode not in ("diver", "rank"):
            files.append(model_path or PHASE3 / "models" / (args["model"] + ".pt"))
        for mode_key, model in (("diver", "diver"), ("compose", "diver"),
                                ("learned", "selector"), ("rank", "ranker")):
            if mode == mode_key:
                files.append(PHASE3 / (model + ".pt"))
    groups = {
        "infer": (),
        "evaluate": [args.get("split")],
        "fit": ["train", *([args["extra"]] if args.get("extra") else [])],
        "ppo": ["train", "valid"],
    }[operation]
    for group in groups:
        inputs, names = group_inputs(group)
        files.extend(inputs)
        rooms.update(names)
    if operation == "evaluate":
        files.append(model_path or PHASE3 / "models" / (args["model"] + ".pt"))
    if operation == "ppo":
        files.append(PHASE2 / "models/timed11.pt")
    for room in rooms:
        if not re.fullmatch(r"LAB_[A-Z0-9_]+", room):
            raise ValueError(f"Invalid room in experiment inputs: {room}")
        files.extend(ROOMS / (room + suffix) for suffix in (".txt", ".json", "_1.png"))

    env = dict(python=sys.version, system=platform.platform(), cpu=platform.processor(),
               packages=packages(), threads={key: os.getenv(key) for key in
               ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
    if any(env["packages"][name] is None for name in ("numpy", "scipy", "torch", "gymnasium")):
        raise ValueError("Use .venv/Scripts/python with experiments/phase2/requirements-cpu.txt")
    if runtime:
        info = read_json(endpoint(runtime))
        game, port = LIVE[runtime]
        if (info.get("runtime") != str((Path("outputs") / game).resolve())
                or info.get("rooms") != str(ROOMS.resolve()) or info.get("port") != port
                or "settings" not in info):
            raise ValueError(f"Launch the declared runtime using research launch {runtime}")
        env["game_settings"] = info["settings"]
        files.extend(runtime_files(runtime))
        paths.append(Path("tools/launch_game.py"))
    return dict(code=snapshot(paths), inputs=snapshot(files), environment=env)


def changed_identity(old, new):
    return [
        f"{section}/{key}"
        for section in ("code", "inputs", "environment")
        for key in sorted(old[section].keys() | new[section].keys())
        if old[section].get(key) != new[section].get(key)
    ]


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_json(path, data):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


@contextmanager
def lock(path):
    """Release the operating-system lock on exit, including process termination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if not path.stat().st_size:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            from msvcrt import LK_NBLCK, locking

            acquire = lambda: locking(stream.fileno(), LK_NBLCK, 1)
        else:
            from fcntl import LOCK_EX, LOCK_NB, flock

            acquire = lambda: flock(stream, LOCK_EX | LOCK_NB)
        try:
            acquire()
        except OSError as exc:
            raise ValueError(f"Another managed operation holds {path}") from exc
        yield


def launch(runtime):
    game, port = LIVE[runtime]
    with lock(BASE / f"{runtime}.lock"):
        return subprocess.call([sys.executable, "-m", "tools.launch_game",
                                "--runtime", str(Path("outputs") / game),
                                "--endpoint", str(endpoint(runtime)), "--port", str(port)])


def ping(runtime):
    from simulator.bridge import RainWorldEnvironment

    with RainWorldEnvironment(endpoint(runtime), timeout=3) as env:
        return env.status()["game_version"]


def check_live_inputs(runtime):
    info = read_json(endpoint(runtime))
    if "started_ns" not in info:
        raise ValueError(f"Restart the private game using research launch {runtime}")
    for path in runtime_files(runtime):
        if path.suffix in (".dll", ".exe") and path.stat().st_mtime_ns > info["started_ns"]:
            raise ValueError(f"Runtime binary changed after launch: {path}. Restart the private game.")
    if ping(runtime) != "v1.11.8":
        raise ValueError("Managed native runs require Rain World v1.11.8")


def _execute(spec, outputs, attempt):
    runtime = spec["runtime"]
    operation = spec["operation"]
    args = dict(spec["args"])
    model_from = args.pop("model_from", None)
    if model_from:
        args["model_dir"] = fit_checkpoint(model_from).parent
    if runtime:
        check_live_inputs(runtime)
        args["endpoint"] = endpoint(runtime)
    if operation == "infer":
        from experiments.phase3.infer import solve

        case = {key: args.pop(key) for key in ("room", "spawn", "goal", "seed", "limit", "skill")}
        attempts = solve(case, f"try-{attempt:03}", root=outputs, **args)
        return dict(attempts=len(attempts), outcome=attempts[-1]["status"])
    if operation == "evaluate":
        from experiments.phase3.models import evaluate
        from tools.research_assets import metrics

        name, split = args.pop("model"), args.pop("split")
        evaluate(name, split, root=outputs, **args)
        return metrics(outputs / f"{name}-{split}")
    if operation == "fit":
        from experiments.phase3.models import fit

        fit("policy", model_dir=outputs, **args)
        return dict(checkpoint="policy.pt", epochs=len(read_json(outputs / "policy.json")["curve"]))
    from experiments.phase3.ppo import train

    train(output_root=outputs, preserve_partial=True, **args)
    prefix = "probe" if args["simple"] else "ppo"
    group = f"{prefix}{args['version']}s{args['seed']}"
    return dict(checkpoint=f"{group}/latest.pt", rounds=len(read_json(outputs / group / "curve.json")["curve"]))


def verify_run(path, receipt):
    if receipt["state"] != "complete":
        return dict(state=receipt["state"], reason=receipt.get("error", "Run has no completed receipt"))
    outputs = path / "artifacts"
    records = receipt["artifacts"]
    result = verify_files(outputs, records)
    extra = sorted(p.relative_to(outputs).as_posix() for p in outputs.rglob("*")
                   if p.is_file() and p.relative_to(outputs).as_posix() not in records)
    if extra:
        result.update(state="invalid", unexpected=extra)
    return result


def run(name, spec=None):
    path = RUNS / safe_name(name)
    receipt_path = path / "run.json"
    with lock(path / ".lock"):
        if receipt_path.exists():
            receipt = read_json(receipt_path)
            if receipt["schema"] != 1 or (spec is not None and spec != receipt["spec"]):
                raise ValueError(f"Different run specification in {receipt_path}. Choose a new name.")
            spec = receipt["spec"]
        elif spec is None:
            raise ValueError(f"No managed run to resume: {receipt_path}")
        else:
            if any(entry.name != ".lock" for entry in path.iterdir()):
                raise ValueError(f"Run directory already contains artifacts without a receipt: {path}. Choose a new name.")
            receipt = None

        current = identity(spec)
        if receipt:
            changes = changed_identity(receipt["identity"], current)
            if changes:
                raise ValueError(f"Run identity changed ({', '.join(changes[:5])}). Restore inputs or use a new name.")
            if receipt["state"] == "complete":
                result = verify_run(path, receipt)
                if result["state"] != "complete":
                    raise ValueError(f"Existing run {result['state']}: {result}. Preserve it and use a new name.")
                return dict(name=name, state="complete", reused=True, result=receipt["result"],
                            receipt=receipt_path.as_posix())
            if receipt["state"] == "invalid":
                raise ValueError(f"Run invalidated during execution: {receipt_path}. Use a new name.")
        else:
            receipt = dict(schema=1, spec=spec, identity=current, created=utc_now(), attempts=[])

        outputs = path / "artifacts"
        outputs.mkdir(exist_ok=True)
        attempt = len(receipt["attempts"]) + 1
        log = path / f"attempt-{attempt:03}.log"
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        receipt["attempts"].append(dict(start=utc_now(), log=log.name, commit=commit))
        receipt.update(state="incomplete", error=None)
        write_json(receipt_path, receipt)
        try:
            session = lock(BASE / f"{spec['runtime']}.lock") if spec["runtime"] else nullcontext()
            with session, log.open("x", encoding="utf-8", buffering=1) as stream:
                with redirect_stdout(stream), redirect_stderr(stream):
                    result = _execute(spec, outputs, attempt)
            try:
                changes = changed_identity(current, identity(spec))
                if changes:
                    raise ValueError(f"Inputs changed during execution: {', '.join(changes[:5])}")
            except (OSError, ValueError, KeyError):
                receipt["state"] = "invalid"
                raise
            artifact_files = [p for p in outputs.rglob("*") if p.is_file()]
            if not artifact_files:
                raise ValueError("Experiment produced no artifacts")
            receipt.update(state="complete", result=result, artifacts=snapshot(artifact_files, root=outputs))
        except (Exception, KeyboardInterrupt) as exc:
            import traceback

            with log.open("a", encoding="utf-8") as stream:
                traceback.print_exc(file=stream)
            if receipt["state"] != "invalid":
                receipt["state"] = "incomplete" if isinstance(exc, KeyboardInterrupt) else "failed"
            receipt["error"] = str(exc) or type(exc).__name__
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise ValueError(f"{receipt['error']} ({log})") from exc
        finally:
            receipt["attempts"][-1].update(end=utc_now(), state=receipt["state"])
            write_json(receipt_path, receipt)
        return dict(name=name, state="complete", reused=False, result=result, receipt=receipt_path.as_posix())
