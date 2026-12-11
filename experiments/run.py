"""Run a batch of scripted experiments and store content-addressed results."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from simulator.bridge import RainWorldEnvironment, normalize_action

TARGET_EVENTS = ("shortcut_enter", "shortcut_exit", "room_changed", "thrown", "dead")


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def store(directory, value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    key = hashlib.sha256(payload.encode()).hexdigest()
    path = Path(directory) / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="ascii").rstrip("\n") != payload:
            raise ValueError(f"Inconsistent data at {path}")
    else:
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="ascii", delete=False) as file:
            staging = Path(file.name)
        try:
            staging.write_text(payload + "\n", encoding="ascii")
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
    return key


def hit_target(target, state):
    event = target.get("event")
    if event and not state[event]:
        return False
    if "room" in target and target["room"] != state["room"]:
        return False
    if "tile" in target:
        position = state["chunks"][0]["position"]
        if [int(position["x"] // 20), int(position["y"] // 20)] != target["tile"]:
            return False
    return True


def run_trial(env, spec, output):
    room = spec["room"]
    mode = spec.get("mode", "debug")
    settings = {
        "character": spec.get("character", "Survivor"), "seed": spec.get("seed", 0),
        "spawn": spec.get("spawn", "start"), "items": spec.get("items", []),
    }
    target = spec.get("target")
    if target is not None:
        if not isinstance(target, dict) or not target or target.keys() - {"tile", "room", "event"}:
            raise ValueError("Target must use tile, room or event.")
        if "event" in target and target["event"] not in TARGET_EVENTS:
            raise ValueError("Unknown target event.")
        if "tile" in target and (not isinstance(target["tile"], list) or len(target["tile"]) != 2 or
                                 any(type(coord) is not int for coord in target["tile"])):
            raise ValueError("Target tile needs two integer coordinates.")
    commands = [{"ticks": cmd["ticks"], "action": normalize_action(cmd.get("action"))}
                for cmd in spec["commands"]]
    env.set_mode(mode)
    env.load_room(room)
    initial = env.reset(**settings)
    terrain_id = store(output / "terrain", env.terrain())
    frames = []
    events = []
    termination = "sequence_complete"
    for command in commands:
        result = env.step(**command, trace=True)
        frames.extend(result["frames"])
        events.extend(result["events"])
        if result["termination"] != "tick_limit":
            termination = result["termination"]
            break
    data = {
        "schema": 1, "protocol": 1, "sampling": "each_physics_tick", "game_version": env.status()["game_version"],
        "environment": {"room": room, "mode": mode, **settings, "terrain_id": terrain_id},
        "initial": initial, "commands": commands, "frames": frames, "events": events,
        "termination": termination, "target": target,
        "target_triggered": None if target is None else any(s is not None and hit_target(target, s) for s in [initial, *frames]),
    }
    return store(output / "trials", data), data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--endpoint", type=Path, default=Path("outputs/endpoint.json"))
    parser.add_argument("--output", type=Path, default=Path("outputs/dataset"))
    args = parser.parse_args()
    trials = json.loads(args.config.read_text(encoding="utf-8"))["trials"]
    with RainWorldEnvironment(args.endpoint) as env:
        for spec in trials:
            trial, result = run_trial(env, spec, args.output)
            print(f"{trial}  {len(result['frames'])} ticks  {result['termination']}")


if __name__ == "__main__":
    main()
