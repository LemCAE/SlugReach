"""Collect, train, evaluate, or replay the E00 Rain World experiment."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
import traceback

from simulator.bridge import RainWorldEnvironment

from .live import Live


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("collect", "train", "evaluate", "replay"))
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--endpoint", default="outputs/e00/endpoint.json", type=Path)
    p.add_argument("--rooms", default="outputs/rooms", type=Path)
    p.add_argument("--seed", type=int, default=20261211)
    p.add_argument("--demos", type=int, default=1000)
    p.add_argument("--decisions", type=int, default=50000)
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--sparse", action="store_true")
    p.add_argument("--resume", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--trace", type=Path)
    p.add_argument("--task")
    p.add_argument("--stochastic", action="store_true")
    args = p.parse_args()
    if args.stage == "replay" and bool(args.trace) == bool(args.checkpoint and args.task):
        p.error("Replay requires --trace or --checkpoint with --task.")
    if args.demos < 3 or args.decisions < 1 or args.epochs < 1 or args.threads < 1:
        p.error("Budgets and threads must be positive; demos must be at least three.")
    return args


def main():
    args = arguments()
    if args.stage == "collect":
        args.run.mkdir(parents=True, exist_ok=False)
    elif not args.run.is_dir():
        raise SystemExit("Collect into the run directory first.")
    live = Live(args.run)
    try:
        from .environment import Environment, OBS_VERSION
        from .teacher import collect, dump
        from .tasks import build
        live.emit("CONFIG", f"{args.stage}: {vars(args)}; checkpoints={args.run / 'checkpoints'}; "
                  f"TensorBoard: {sys.executable} -m tensorboard.main --logdir {args.run / 'tb'} "
                  "--host 127.0.0.1 --port 6006 | http://127.0.0.1:6006")
        if args.stage != "replay":
            live.enable_tensorboard()
        with RainWorldEnvironment(args.endpoint) as bridge:
            bridge.set_mode("debug" if args.stage == "replay" else "training")
            env = Environment(bridge, shaping=not args.sparse)
            if args.stage == "collect":
                import numpy as np
                status = bridge.status()
                dump(args.run / "config.json", dict(seed=args.seed, demos=args.demos,
                     game=status["game_version"], observation=OBS_VERSION,
                     python=sys.version, platform=platform.platform(),
                     revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                     dirty=subprocess.check_output(["git", "status", "--porcelain"], text=True).splitlines()))
                manifest = build(args.rooms, args.seed)
                dump(args.run / "manifest.json", manifest)
                collect(env, manifest, args.run, args.seed, args.demos, live)
                np.savez_compressed(args.run / "terrain.npz", **{name: data[0]
                                     for name, data in env.cache.items()})
                dump(args.run / "terrain_hashes.json", {name: data[1] for name, data in env.cache.items()})
            else:
                from .learning import run_stage
                run_stage(env, args, live)
        live.emit("DONE", args.stage)
    except BaseException:
        live.emit("ERROR", traceback.format_exc())
        raise
    finally:
        live.close()


if __name__ == "__main__":
    main()
