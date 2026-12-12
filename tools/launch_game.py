"""Launch the private game copy and write its local endpoint."""
import argparse
import json
import os
import secrets
import socket
import subprocess
from time import time_ns
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path("outputs/game"))
    parser.add_argument("--rooms", type=Path, default=Path("outputs/rooms"))
    parser.add_argument("--endpoint", type=Path, default=Path("outputs/endpoint.json"))
    parser.add_argument("--port", type=int, default=27844)
    parser.add_argument("--wait", action="store_true", help="Keep this launcher attached to the game process.")
    args = parser.parse_args()
    game = args.runtime.resolve()
    if not (game / ".slugreach-runtime").is_file():
        parser.error("Run tools/prepare_game.ps1 first.")
    if not args.rooms.is_dir():
        parser.error("Generate experiment rooms first.")
    if not 1024 <= args.port <= 65535:
        parser.error("Port must be between 1024 and 65535.")
    with socket.socket() as check:
        check.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            check.bind(("127.0.0.1", args.port))
        except OSError as exc:
            parser.error(f"Cannot use the bridge port: {exc}")
    args.endpoint.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(24)
    log = args.endpoint.parent.resolve() / "unity-player.log"
    settings = {key: os.environ.get(key) for key in
                ("SLUGREACH_LOAD_60", "SLUGREACH_RETAIN_LABELS", "SLUGREACH_LEGACY_TIMING")}
    started_ns = time_ns()
    process = subprocess.Popen([
        str(game / "RainWorld.exe"), "-screen-fullscreen", "0", "-screen-width", "960",
        "-screen-height", "540", "-logFile", str(log),
    ], cwd=game, env={
        **os.environ, "SLUGREACH_TOKEN": token, "SLUGREACH_PORT": str(args.port),
        "SLUGREACH_ROOMS": str(args.rooms.resolve()),
    }, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    temp = args.endpoint.with_suffix(".part")
    temp.write_text(json.dumps(dict(port=args.port, token=token, pid=process.pid,
                                    runtime=str(game), rooms=str(args.rooms.resolve()),
                                    settings=settings, started_ns=started_ns)) + "\n", encoding="utf-8")
    temp.replace(args.endpoint)
    print(f"Rain World PID {process.pid}. Endpoint: {args.endpoint}. Log: {log}", flush=True)
    if args.wait:
        raise SystemExit(process.wait())


if __name__ == "__main__":
    main()
