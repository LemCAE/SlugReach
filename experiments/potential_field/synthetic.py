"""Small procedural rooms for isolating individual field mechanisms."""

import numpy as np

from .maps import Room, classify_shortcuts


CASES = {
    "flat": "平坦空间",
    "wall": "隔墙与单侧缺口",
    "u": "U 形绕行",
    "steps": "错落平台",
    "pole": "竖杆与高处目标",
    "hanging": "双面平台与悬挂杆",
    "three-high": "三根悬挂杆 → 右上入口",
    "three-low": "三根悬挂杆 → 右下平台",
    "spacing": "三根悬挂杆 · 可变间距",
    "gravity-normal": "同一房间 · 普通重力",
    "gravity-low": "同一房间 · 低重力",
    "gravity-zero": "同一房间 · 无重力",
    "shortcut-sealed": "快捷管道 · 封闭隔墙",
    "shortcut-detour": "快捷管道 · 左绕行与右管道",
    "shortcut-loop": "快捷管道 · 连续管道与环路",
    "shortcut-isolated": "快捷管道 · 与目标隔绝",
    "shortcut-target": "快捷管道 · 目标在端点",
    "shortcut-terrain": "快捷管道 · 悬挂杆与平台",
}


def catalogue():
    return [{"key": f"lab/{key}", "version": "lab", "region": "LAB", "label": name}
            for key, name in CASES.items()]


def shortcut_room(case, label, spacing):
    palette = [[0], [1], [3], [0, 1], [4, 3], [1, 3]]
    grid = np.zeros((33, 64), dtype=np.uint8)
    grid[0, :] = 1
    target = (51, 25)
    traces = []

    def pipe(x, low, high):
        grid[low:high+1, x] = 5
        for mouth in (low, high):
            grid[mouth, x-1:x+2] = (1, 4, 1)
        path = [(x, y) for y in range(low, high+1)]
        for order in (path, path[::-1]):
            traces.append({"kind": "normal", "start": order[0], "end": order[-1], "path": order})

    if case == "shortcut-loop":
        grid[9:12, :] = 1
        grid[20:23, :] = 1
        pipe(40, 8, 12)
        pipe(52, 8, 12)
        pipe(52, 19, 23)
    else:
        wall_start = 7 if case in {"shortcut-detour", "shortcut-terrain"} else 0
        grid[14:19, wall_start:] = 1
        pipe(52, 13, 19)
        if case == "shortcut-isolated":
            grid[:, 24] = 1
            target = (14, 25)
        elif case == "shortcut-target":
            target = (52, 19)
        elif case == "shortcut-terrain":
            for x in (22, 33, 44):
                grid[6:14, x] = 3
            grid[4, 31:45] = 2
            grid[23, 41:56] = 2
    shortcuts, status = classify_shortcuts(grid, palette, traces, ())
    portals = [{"cell": p["start"], "end": p["end"], "kind": p["kind"],
                "target": None, "status": "fixture", "path": p["path"],
                "topology_status": status[p["start"]]} for p in traces]
    return Room(f"lab/{case}", label, grid, palette, portals, target, 1.,
                "合成设置，默认重力 1。", {"source": "procedural", "spacing": spacing}, shortcuts)


def room(case, spacing=10):
    if type(spacing) is not int or not 4 <= spacing <= 18:
        raise ValueError("杆间距需要为 4–18 的整数")
    label = CASES[case]
    if case.startswith("shortcut-"):
        return shortcut_room(case, label, spacing)
    palette = [[0], [1], [3], [0, 1], [0, 2], [4], [1, 3]]
    grid = np.zeros((29, 64), dtype=np.uint8)
    grid[0, :] = 1
    target = (56, 14)
    gravity = {"gravity-low": .25, "gravity-zero": 0.}.get(case, 1.)
    if case == "wall":
        grid[1:24, 32] = 1
    elif case == "u":
        grid[2:23, [20, 41]] = 1
        grid[2, 20:42] = 1
        target = (31, 7)
    elif case == "steps":
        for x, y in [(5, 4), (20, 8), (35, 12), (51, 16)]:
            grid[y, x:x+9] = 3
        target = (57, 17)
    elif case == "pole" or case.startswith("gravity-"):
        grid[1:22, 42] = 3
        grid[20, 43:56] = 1
        grid[20, 47:52] = 4
        target = (51, 22)
    elif case == "hanging":
        grid[18, 13:51] = 1
        grid[8:18, 32] = 3
        target = (32, 16)
    elif case in {"three-high", "three-low", "spacing"}:
        gap = spacing if case == "spacing" else 10
        for x in (43-2*gap, 43-gap, 43):
            grid[23, x-2:x+3] = 1
            grid[12:23, x] = 3
        grid[18, 52:64] = 1
        grid[5, 45:64] = 1
        target = (56, 6) if case == "three-low" else (59, 20)
    portals = []
    if case in {"three-high", "spacing"}:
        x, y = target
        grid[y, x] = 5
        grid[y, x+1:] = 6
        portals = [{"cell": target, "kind": "exit", "target": "合成入口", "status": "fixture",
                    "path": [(i, y) for i in range(x, grid.shape[1])]}]
    return Room(f"lab/{case}", label, grid, palette, portals, target, gravity,
                f"合成设置，默认重力 {gravity:g}。", {"source": "procedural", "spacing": spacing})
