"""Loopback-only HTTP viewer. Run from the SlugReach repository root."""

from argparse import ArgumentParser
from dataclasses import asdict, fields
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import os
from urllib.parse import parse_qs, urlsplit

import numpy as np

from . import synthetic
from .maps import DEFAULT_MAPS, SlugGPS
from .model import DIRECTIONS, PRESETS, Options, Parameters, generate


WEB = Path(__file__).with_name("web")
FILES = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
         "/style.css": ("style.css", "text/css"), "/map.js": ("map.js", "text/javascript")}


def serial(array):
    return np.where(np.isfinite(array), array, None).ravel().tolist()


def resolve_room(maps, key, spacing):
    if key.startswith("lab/"):
        return synthetic.room(key.split("/", 1)[1], spacing)
    if maps is None:
        raise ValueError("启动时未找到 SlugGPS 地图")
    return maps.room(key)


def calculate(room, target, gravity, config):
    params = Parameters(**config["parameters"])
    options = Options(**config["options"])
    result = generate(*room.geometry(), target, gravity, options, params,
                      shortcuts=(link["endpoints"] for link in room.shortcuts))
    active_pairs = set(result.coupled_shortcuts)
    return {
        "options": {"preset": options.preset, **options.active}, "parameters": asdict(params),
        "shortcut_topology": {
            "model": "zero_cost_merge", "cost": 0, "enabled": options.active["shortcut"],
            "connections": [link for link in room.shortcuts if tuple(sorted(link["endpoints"])) in active_pairs],
        },
        "potential": serial(result.potential), "platform": serial(result.platform),
        "vertical_beam": serial(result.vertical_beam), "horizontal_beam": serial(result.horizontal_beam),
        "coefficients": {name: serial(array) for name, array in result.coefficients.items()},
        "decay": serial(result.decay), "diagnostics": result.diagnostics,
    }


def handler_for(maps, source_message):
    catalogue = synthetic.catalogue() + (maps.catalogue() if maps else [])
    config = {"rooms": catalogue, "source_message": source_message, "directions": DIRECTIONS,
              "presets": {key: {"label": data[0], "options": Options(key).active}
                          for key, data in PRESETS.items()},
              "parameters": {field.name: {"default": field.default, **field.metadata}
                             for field in fields(Parameters)}}

    class Handler(BaseHTTPRequestHandler):
        def send_bytes(self, data, kind, status=200):
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, payload, status=200):
            self.send_bytes(json.dumps(payload, ensure_ascii=False, allow_nan=False,
                                       separators=(",", ":")).encode("utf-8"), "application/json", status)

        def do_GET(self):
            route = urlsplit(self.path)
            try:
                if route.path in FILES:
                    file, mime = FILES[route.path]
                    self.send_bytes((WEB / file).read_bytes(), mime)
                elif route.path == "/api/catalogue":
                    self.send_json(config)
                elif route.path == "/api/room":
                    query = parse_qs(route.query)
                    room = resolve_room(maps, query["key"][0], int(query.get("spacing", ["10"])[0]))
                    self.send_json(room.payload())
                elif route.path == "/favicon.ico":
                    self.send_bytes(b"", "image/x-icon", 204)
                else:
                    self.send_json({"error": "页面不存在"}, 404)
            except (KeyError, ValueError, OSError) as error:
                self.send_json({"error": str(error)}, 400)

        def do_POST(self):
            if self.path != "/api/solve":
                self.send_json({"error": "接口不存在"}, 404)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 20_000 or self.headers.get_content_type() != "application/json":
                    raise ValueError("请求须为不大于 20 KB 的 JSON")
                data = json.loads(self.rfile.read(size))
                room = resolve_room(maps, data["key"], data["spacing"])
                configs = data["configs"]
                if len(configs) not in (1, 2):
                    raise ValueError("请选择一到两组参数")
                results = [calculate(room, tuple(data["target"]), data["gravity"], entry) for entry in configs]
                self.send_json({"key": room.key, "target": data["target"], "gravity": data["gravity"],
                                "spacing": data["spacing"], "results": results})
            except (TypeError, AttributeError, KeyError, ValueError, OverflowError, ArithmeticError, OSError) as error:
                self.send_json({"error": str(error)}, 400)

    return Handler


def main():
    parser = ArgumentParser(description="SlugReach 势场实验查看器")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--maps", type=Path, help="SlugGPS 快照 ZIP 或已解包数据集目录")
    group.add_argument("--synthetic-only", action="store_true", help="只加载合成案例")
    parser.add_argument("--port", type=int, default=8791)
    args = parser.parse_args()
    configured = args.maps or os.environ.get("SLUGGPS_MAPS")
    path = Path(configured) if configured else DEFAULT_MAPS
    if args.synthetic_only:
        maps, message = None, "仅合成案例"
    elif configured or path.exists():
        maps = SlugGPS(path)
        message = f"SlugGPS 快照载入 · {len(maps.rooms):,} 个房间实例"
    else:
        maps, message = None, "未找到默认 SlugGPS 快照；启动时可用 --maps 指定路径"
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(maps, message)) as server:
        print(f"{message}\nhttp://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
