"""Read the SlugGPS Phase 0 v1 snapshot or its already unpacked directory."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import gzip
import json
import os
import re

import numpy as np

from .model import DIRECTIONS, support


SNAPSHOT = "phase0-rw1.11.8-s1-1844f0dd"
_SIBLING_MAPS = (Path(__file__).resolve().parents[3] / "SlugGPS" / "datasets" / "navigation" /
                 SNAPSHOT / f"sluggps-navigation-{SNAPSHOT}.zip")
DEFAULT_MAPS = Path(os.environ["SLUGGPS_MAPS"]) if os.environ.get("SLUGGPS_MAPS") else _SIBLING_MAPS


def digest(value):
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(serialized.encode("utf-8")).hexdigest()


def classify_shortcuts(indices, palette, raw, world_mouths):
    """Recognize statically unambiguous vanilla Normal shortcuts."""
    height, width = indices.shape
    flags = {3, 4, 5, 9, 12}
    special = flags - {3}
    starts = {tuple(pipe["start"]): pipe for pipe in raw}

    def code(cell):
        x, y = cell
        return palette[indices[y, x]] if 0 <= x < width and 0 <= y < height else None

    def neighbors(cell):
        x, y = cell
        for dx, dy in DIRECTIONS.values():
            yield (x + dx, y + dy)

    links = []
    status = {}
    for start, pipe in starts.items():
        end = tuple(pipe["end"])
        if pipe["kind"] != "normal":
            status[start] = "excluded_kind"
            continue
        reverse = starts.get(end)
        path = tuple(map(tuple, pipe["path"]))
        if (
            start == end or reverse is None or reverse["kind"] != "normal" or
            tuple(reverse["end"]) != start or tuple(map(tuple, reverse["path"])) != path[::-1] or
            not path or path[0] != start or path[-1] != end or len(set(path)) != len(path)
        ):
            status[start] = "unconfirmed_direction"
            continue
        if start in status:
            continue  # The reciprocal record has already been checked.
        reason = "confirmed"
        ends = (start, end)
        if any(mouth in world_mouths for mouth in ends):
            reason = "world_entrance"
        else:
            for i, cell in enumerate(path):
                tile = code(cell)
                before_and_after = set(path[max(0, i-1):i] + path[i+1:i+2])
                native_neighbors = {p for p in neighbors(cell) if (c := code(p)) and flags.intersection(c[1:])}
                if (not tile or 3 not in tile[1:] or special.intersection(tile[1:]) or
                        (tile[0] == 4) != (cell in ends) or native_neighbors != before_and_after):
                    reason = "ambiguous_path"
                    break
        openings = []
        if reason == "confirmed":
            for mouth in ends:
                adjacent = [(p, code(p)) for p in neighbors(mouth)]
                # Room.ShorcutEntranceHoleDirection selects a non-Solid cardinal neighbor.
                # Require one clear opening so it has the same meaning in both directions.
                outside = [(p, c) for p, c in adjacent if c is not None and c[0] != 1]
                if (any(c is None for _, c in adjacent) or len(outside) != 1 or
                        outside[0][0] in path or outside[0][1][0] not in (0, 3) or
                        flags.intersection(outside[0][1][1:])):
                    reason = "ambiguous_opening"
                    break
                openings.append(outside[0][0])
        status.update(dict.fromkeys(ends, reason))
        if reason == "confirmed":
            links.append({"endpoints": ends, "openings": tuple(openings),
                          "path": path, "source": "sluggps_reciprocal_normal"})
    return tuple(links), status


@dataclass
class Room:
    key: str
    label: str
    indices: np.ndarray
    palette: list
    portals: list
    target: tuple[int, int]
    gravity: float
    gravity_source: str
    provenance: dict
    shortcuts: tuple = ()

    def geometry(self):
        kinds = np.array([tile[0] for tile in self.palette])[self.indices]
        vertical = np.array([1 in tile[1:] for tile in self.palette])[self.indices]
        horizontal = np.array([2 in tile[1:] for tile in self.palette])[self.indices]
        return kinds, vertical, horizontal

    def payload(self):
        kinds, _, _ = self.geometry()
        height, width = kinds.shape
        return {
            "key": self.key, "label": self.label, "width": width, "height": height,
            "palette": self.palette, "indices": self.indices.ravel().tolist(),
            "support": support(kinds).ravel().tolist(), "portals": self.portals, "shortcuts": self.shortcuts,
            "target": self.target, "gravity": self.gravity, "gravity_source": self.gravity_source,
            "provenance": self.provenance,
        }


class SlugGPS:
    def __init__(self, path):
        self.path = Path(path).resolve()
        manifest = self.read("dataset.json.gz")
        if (manifest.get("schema_version"), manifest.get("coordinates", {}).get("tile_order")) != (
            1, "columns_left_to_right_top_to_bottom"
        ) or manifest["coordinates"].get("origin") != "bottom_left":
            raise ValueError("只支持 SlugGPS Phase 0 v1 左下原点数据")
        self.hash = manifest.pop("content_sha256")
        if digest(manifest) != self.hash:
            raise ValueError("SlugGPS 数据集清单哈希不匹配")
        self.manifest = manifest
        self.rooms = manifest["rooms"]

    def read(self, member):
        if self.path.is_dir():
            data = (self.path / member).read_bytes()
        else:
            with ZipFile(self.path) as archive:
                data = archive.read(member)
        return json.loads(gzip.decompress(data))

    def catalogue(self):
        return [{"key": key, "version": r["map_id"], "region": r["region"], "label": r["room"]}
                for key, r in self.rooms.items()]

    @lru_cache(maxsize=32)
    def terrain(self, terrain_id):
        if not re.fullmatch(r"[a-f0-9]{64}", terrain_id):
            raise ValueError("无效的 SlugGPS 地形哈希")
        data = self.read(f"terrain/{terrain_id}.json.gz")
        if digest(data) != terrain_id:
            raise ValueError("SlugGPS 地形哈希不匹配")
        width, height = data["width"], data["height"]
        palette = data["palette"]
        indices = np.array(data["cells"], dtype=int)
        if min(width, height) <= 0 or not palette or indices.size != width*height or (
            indices.min() < 0 or indices.max() >= len(palette)
        ):
            raise ValueError("无效的 SlugGPS 地形格")
        return data, indices.reshape(width, height).T[::-1].copy()

    def room(self, key):
        instance = self.rooms[key]
        terrain_id = instance["terrain"]
        data, indices = self.terrain(terrain_id)
        kinds = np.array([tile[0] for tile in data["palette"]])[indices]
        links = {tuple(cell): link for link in instance["links"] for cell in link["entrances"]}
        shortcuts, shortcut_status = classify_shortcuts(indices, data["palette"], data["shortcuts"], links)
        portals = []
        for pipe in data["shortcuts"]:
            start = tuple(pipe["start"])
            link = links.get(start, {})
            x, y = start
            if 0 <= y < kinds.shape[0] and 0 <= x < kinds.shape[1] and kinds[y, x] == 4:
                portals.append({"cell": start, "kind": pipe["kind"], "target": link.get("target"),
                                "status": link.get("status"), "path": pipe["path"], "end": pipe["end"],
                                "topology_status": shortcut_status[start]})
        exits = [tuple(p["cell"]) for p in portals if p["kind"] == "exit" and p["target"]]
        free = np.argwhere(np.isin(kinds, (0, 3, 4)))
        if not free.size:
            raise ValueError("房间无可用格点")
        y, x = free[np.argmin(np.square(free - (np.array(kinds.shape)-1)/2).sum(axis=1))]
        target = exits[0] if exits else (int(x), int(y))
        settings = instance["settings"]
        lines = self.manifest["settings"].get(settings, {}).get("lines", [])
        gravity_hints = [line for line in lines if re.match(r"\s*(Gravity|Effects|Template)\s*:", line, re.I)]
        room_asset = self.manifest["room_assets"][instance["room_asset"]]
        return Room(key, instance["room"], indices, data["palette"], portals, target, 1.,
                    "实测重力未知，1 为实验假设。", {
                        "source": "SlugGPS Phase 0 schema 1", "game_version": self.manifest["game_version"],
                        "dataset_sha256": self.hash, "terrain_sha256": terrain_id,
                        "settings": settings, "gravity_hints": gravity_hints,
                        "water_level_tile": room_asset["water_level_tile"], "issues": instance["issues"],
                    }, shortcuts)
