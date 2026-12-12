"""Synchronous, local Rain World experiment interface."""
import json
import socket
import time
from collections.abc import Mapping
from pathlib import Path

MAX_REPLY = 16 * 1024 * 1024


class BridgeError(RuntimeError):
    """The game rejected a command, or a connection failed."""


class RainWorldEnvironment:
    def __init__(self, endpoint="outputs/endpoint.json", *, timeout=55):
        endpoint = json.loads(Path(endpoint).read_text(encoding="utf-8"))
        self._token = endpoint["token"]
        try:
            self._socket = socket.create_connection(("127.0.0.1", endpoint["port"]), timeout)
        except OSError as exc:
            raise BridgeError("Cannot connect to SlugReach. Start the private game with tools.launch_game.") from exc
        self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._reader = self._socket.makefile("rb")
        self._room = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._reader.close()
        self._socket.close()

    def _request(self, op, **payload):
        message = {"schema": 1, "token": self._token, "op": op, **payload}
        profile = payload.get("profile", False)
        stamp = time.perf_counter_ns
        try:
            start = stamp() if profile else 0
            encoded = json.dumps(message, allow_nan=False).encode() + b"\n"
            packed = stamp() if profile else 0
            self._socket.sendall(encoded)
            sent = stamp() if profile else 0
            raw = self._reader.readline(MAX_REPLY + 1)
            received = stamp() if profile else 0
            if not raw.endswith(b"\n") or len(raw) > MAX_REPLY:
                raise ValueError("Connection closed or oversized reply.")
            result = json.loads(raw)
            if result["schema"] != 1:
                raise ValueError("Unsupported SlugReach protocol.")
            if profile and "profile" in result:
                segments = result["profile"]
                server_ms = sum(segments[key] for key in (
                    "receive_ms", "parse_ms", "queue_ms", "main_ms", "encode_ms"
                ))
                segments.update(
                    python_encode_ms=(packed-start)/1e6,
                    python_send_ms=(sent-packed)/1e6,
                    python_wait_ms=(received-sent)/1e6,
                    python_decode_ms=(stamp()-received)/1e6,
                    io_unattributed_ms=(received-packed)/1e6-server_ms,
                    request_bytes=len(encoded), reply_bytes=len(raw),
                )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.close()
            raise BridgeError(f"{op}: {exc}. Reconnect and reset before retrying.") from exc
        if not result["ok"]:
            raise BridgeError(f"{op}: {result['error']}")
        return result

    def status(self):
        return self._request("status")

    def set_mode(self, mode):
        return self._request("mode", mode=mode)

    def pause(self):
        return self._request("pause")

    def resume(self):
        return self._request("resume")

    def load_room(self, room):
        """Select a generated room. reset() opens it and returns its first state."""
        self._room = room

    def reset(self, *, character="Survivor", spawn="start", items=(), seed=0, digital_axes=False):
        if self._room is None:
            raise ValueError("Select a room with load_room() first.")
        if type(seed) is not int or not -(2**31) <= seed < 2**31:
            raise ValueError("Seed must be a signed 32-bit integer.")
        payload = {}
        if spawn != "start":
            x, y = spawn
            if type(x) is not int or type(y) is not int:
                raise ValueError("Spawn coordinates must be integer room tiles.")
            payload = {"custom_spawn": True, "spawn_x": x, "spawn_y": y}
        if digital_axes:
            payload["digital_axes"] = True
        result = self._request("reset", room=self._room, character=character,
                               seed=seed, items=list(items), **payload)
        if bool(result.get("digital_axes")) != digital_axes:
            raise BridgeError("Input mode mismatch. Update the private lab Mod.")
        if not result["ready"] or result["state"] is None:
            raise BridgeError("Reset finished without a ready player.")
        self.last_reset_ms = result["elapsed_ms"]
        self.last_room_load_ms = result["room_load_ms"]
        return result["state"]

    def terrain(self):
        return self._request("terrain")["terrain"]

    def step(self, action=None, ticks=1, *, trace=True):
        return self._request("step", action=normalize_action(action), ticks=_ticks(ticks), trace=trace)


def normalize_action(action):
    if action is None:
        action = {}
    if not isinstance(action, Mapping):
        raise ValueError("Action must be a mapping.")
    action = dict(action)
    if "throw" in action and "throw_item" not in action:
        action["throw_item"] = action.pop("throw")
    result = dict(x=0, y=0, jump=False, grab=False, throw_item=False)
    if action.keys() - result.keys():
        raise ValueError("Unknown action fields.")
    result.update(action)
    for axis in ("x", "y"):
        if type(result[axis]) is not int or result[axis] not in (-1, 0, 1):
            raise ValueError(f"{axis} must be -1, 0 or 1.")
    for button in ("jump", "grab", "throw_item"):
        if type(result[button]) is not bool:
            raise ValueError(f"{button} must be a bool.")
    return result


def _ticks(ticks):
    if type(ticks) is not int or not 1 <= ticks <= 4096:
        raise ValueError("Ticks must be an integer in [1, 4096].")
    return ticks
