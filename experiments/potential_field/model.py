"""Pure grid solver. Arrays are indexed [y, x] from the room's lower left."""

from collections import deque
from dataclasses import dataclass, fields
from time import perf_counter

import numpy as np
from scipy.cluster.hierarchy import DisjointSet
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu, spsolve


DIRECTIONS = {"left": (-1, 0), "right": (1, 0), "up": (0, 1), "down": (0, -1)}
PRESETS = {
    "D0": ("欧氏距离", False, False, False, False),
    "D1": ("加权水平／垂直距离", False, False, False, False),
    "D2": ("自由空间最短路径", False, False, False, False),
    "D3": ("均匀衰减扩散", False, False, False, False),
    "D4": ("扩散 + 重力", True, False, False, False),
    "D5": ("扩散 + 重力 + 平台", True, True, False, False),
    "D6": ("扩散 + 重力 + 杆件", True, False, True, False),
    "D7": ("扩散 + 重力 + 平台与杆件", True, True, True, False),
    "D8": ("扩散 + 地形影响核", True, True, True, True),
    "D9": ("D8 + 快捷管道", True, True, True, True),
}


def number(default, label, minimum, maximum, step):
    from dataclasses import field
    return field(default=default, metadata={"label": label, "min": minimum, "max": maximum, "step": step})


@dataclass(frozen=True)
class Parameters:
    decay: float = number(.07, "基础衰减 λ", .001, 5, .001)
    horizontal: float = number(1, "水平导通", .05, 10, .05)
    vertical: float = number(1, "竖直导通", .05, 10, .05)
    gravity_bias: float = number(.35, "重力偏置强度", 0, 2, .01)
    platform_gain: float = number(2, "平台水平导通增量", 0, 20, .1)
    platform_retention: float = number(1.5, "平台衰减减弱", 0, 20, .1)
    platform_width: float = number(4, "平台横向范围（格）", 0, 20, .25)
    platform_height: float = number(5, "平台向上范围（格）", 0, 20, .25)
    beam_gain: float = number(2, "杆件轴向导通增量", 0, 20, .1)
    beam_retention: float = number(2, "杆件衰减减弱", 0, 20, .1)
    beam_width: float = number(10, "杆件横向范围（格）", 0, 20, .25)
    beam_height: float = number(4, "杆件竖向范围（格）", 0, 20, .25)
    distance_scale: float = number(4, "距离势场长度尺度（格）", .1, 100, .1)
    weight_x: float = number(1, "D1 水平距离权重", .1, 10, .1)
    weight_y: float = number(1.5, "D1 垂直距离权重", .1, 10, .1)
    tolerance: float = number(1e-10, "扩散相对残差容差", 1e-15, .1, "any")

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) not in (float, int) or not field.metadata["min"] <= value <= field.metadata["max"]:
                raise ValueError(f"{field.metadata['label']}超出范围")


@dataclass(frozen=True)
class Options:
    preset: str = "D8"
    gravity: bool | None = None
    platform: bool | None = None
    beam: bool | None = None
    kernel: bool | None = None
    shortcut: bool | None = None

    def __post_init__(self):
        if self.preset not in PRESETS:
            raise ValueError("未知算法预设")
        for key in ("gravity", "platform", "beam", "kernel", "shortcut"):
            if getattr(self, key) is not None and type(getattr(self, key)) is not bool:
                raise ValueError(f"{key} 需要布尔值")

    @property
    def active(self):
        flags = {}
        for name, default in zip(("gravity", "platform", "beam", "kernel"), PRESETS[self.preset][1:]):
            override = getattr(self, name)
            flags[name] = self.preset >= "D3" and (default if override is None else override)
        flags["shortcut"] = self.preset >= "D3" and (
            self.preset == "D9" if self.shortcut is None else self.shortcut
        )
        return flags


@dataclass(frozen=True)
class Result:
    potential: np.ndarray
    platform: np.ndarray
    vertical_beam: np.ndarray
    horizontal_beam: np.ndarray
    coefficients: dict[str, np.ndarray]
    decay: np.ndarray
    diagnostics: dict
    coupled_shortcuts: tuple = ()


def shift(array, dx, dy):
    """Shift contents by an offset using zero outside the room."""
    h, w = array.shape
    result = np.zeros_like(array)
    if abs(dx) < w and abs(dy) < h:
        source = np.s_[max(0, -dy):min(h, h-dy), max(0, -dx):min(w, w-dx)]
        dest = np.s_[max(0, dy):min(h, h+dy), max(0, dx):min(w, w+dx)]
        result[dest] = array[source]
    return result


def support(kind):
    return shift(np.isin(kind, (1, 2, 3)), 0, 1) & np.isin(kind, (0, 3, 4))


def influence(seed, free, rx, ry, *, upwards=False):
    """Compact cosine footprint, admitted only along free monotone grid paths."""
    result = seed.astype(float)
    h, w = free.shape
    for sy in ((1,) if upwards else (1, -1)):
        for sx in (1, -1):
            previous = []
            for dy in range(min(int(ry), h - 1) + 1):
                current = []
                for dx in range(min(int(rx), w - 1) + 1):
                    radius = np.hypot(dx/rx if dx else 0, dy/ry if dy else 0)
                    if radius >= 1:
                        break
                    if dx == dy == 0:
                        current.append(seed)
                        continue
                    visible = np.zeros_like(free)
                    if dx:
                        visible |= shift(current[-1], sx, 0)
                    if dy:
                        visible |= shift(previous[dx], 0, sy)
                    visible &= free
                    np.maximum(result, visible * (.5 + .5*np.cos(np.pi*radius)), out=result)
                    current.append(visible)
                previous = current
    return result


def distances(free, target):
    h, w = free.shape
    dist = np.full(free.shape, np.inf)
    x, y = target
    dist[y, x] = 0
    queue = deque([target])
    while queue:
        x, y = queue.popleft()
        for dx, dy in DIRECTIONS.values():
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and free[ny, nx] and np.isinf(dist[ny, nx]):
                dist[ny, nx] = dist[y, x] + 1
                queue.append((nx, ny))
    return dist


def shortcut_pairs(shortcuts, free):
    """Normalize confirmed unordered endpoint pairs supplied by the map adapter."""
    height, width = free.shape
    pairs = set()
    for a, b in shortcuts:
        a, b = tuple(a), tuple(b)
        for x, y in (a, b):
            if type(x) is not int or type(y) is not int or not (0 <= x < width and 0 <= y < height and free[y, x]):
                raise ValueError("快捷管道端点必须位于可用格点")
        if a != b:
            pairs.add(tuple(sorted((a, b))))
    return tuple(sorted(pairs))


def quotient_grid(free, target, pairs):
    """Find the target component, then assign one representative per mouth group."""
    x, y = target
    components, _ = label(free)  # The same four-neighborhood as the local stencil.
    zones = DisjointSet([components[y, x]])
    mouths = DisjointSet()
    for (ax, ay), (bx, by) in pairs:
        a, b = (ax, ay), (bx, by)
        ca, cb = components[ay, ax], components[by, bx]
        zones.add(ca)
        zones.add(cb)
        zones.merge(ca, cb)
        mouths.add(a)
        mouths.add(b)
        mouths.merge(a, b)
    connected = np.isin(components, list(zones.subset(components[y, x])))
    cells = np.arange(free.size).reshape(free.shape)
    for px, py in mouths:
        rx, ry = mouths[(px, py)]
        cells[py, px] = ry * free.shape[1] + rx
    return connected, cells


def diffuse(free, target, coefficients, decay, pairs=()):
    # The homogeneous solution outside the target-connected component is zero.
    x, y = target
    if pairs:
        connected, cells = quotient_grid(free, target, pairs)
        source = connected & (cells == cells[y, x])
    else:
        connected = np.isfinite(distances(free, target))
        source = np.zeros_like(free)
        source[y, x] = True
    unknown = connected & ~source
    index = np.full(free.shape, -1, dtype=int)
    potential = source.astype(float)
    if not unknown.any():
        return potential, connected, 0., 1
    if pairs:
        groups, inverse = np.unique(cells[unknown], return_inverse=True)
        node_count = len(groups)
        index[unknown] = inverse
        diag = decay.copy()
    else:
        node_count = int(unknown.sum())
        index[unknown] = np.arange(node_count)
        diag = decay + sum(coefficients.values())
    rows = []
    cols = []
    weights = []
    rhs = np.zeros(int(unknown.sum()))
    for name, (dx, dy) in DIRECTIONS.items():
        other = shift(index + 1, -dx, -dy) - 1
        k = coefficients[name]
        # An edge between members of the same group contributes k(E-E)=0.
        if pairs:
            k = np.where(index != other, k, 0.)
            diag += k
        mask = unknown & (other >= 0) & (index != other)
        rows.append(index[mask])
        cols.append(other[mask])
        weights.append(-k[mask])
        rhs += (k * shift(source, -dx, -dy))[unknown]
    rows.insert(0, index[unknown])
    cols.insert(0, index[unknown])
    weights.insert(0, diag[unknown])
    if pairs:
        rhs = np.bincount(index[unknown], weights=rhs, minlength=node_count)
    # COO compression adds entries for repeated external edges and member diagonals.
    matrix = coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(node_count, node_count)).tocsc()
    if pairs:
        # The quotient is strictly row diagonally dominant. Keeping its diagonal
        # pivots avoids cancellation from row swaps in very low-potential corridors.
        values = splu(matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0).solve(rhs)
    else:
        values = spsolve(matrix, rhs)
    if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 1):
        raise ArithmeticError("扩散解超出 [0, 1] 或包含非有限值")
    magnitude = abs(matrix) @ values + rhs
    relative = np.divide(abs(matrix @ values - rhs), magnitude,
                         out=np.zeros_like(values), where=magnitude > 0)
    potential[unknown] = values[index[unknown]]
    return potential, connected, float(relative.max()), node_count + 1


def generate(kind, vertical_beam, horizontal_beam, target, gravity,
             options=Options(), parameters=Parameters(), *, shortcuts=()):
    """Return raw potential and diagnostics. 1 is the fixed target, NaN is masked."""
    started = perf_counter()
    p = parameters
    kind = np.asarray(kind)
    v_seed = np.asarray(vertical_beam, dtype=bool)
    h_seed = np.asarray(horizontal_beam, dtype=bool)
    if kind.ndim != 2 or v_seed.shape != kind.shape or h_seed.shape != kind.shape:
        raise ValueError("地形与杆件数组必须是同尺寸的二维矩阵")
    if type(gravity) not in (float, int) or not 0 <= gravity <= 3:
        raise ValueError("重力应在 0–3 之间")
    free = np.isin(kind, (0, 3, 4))  # Mask slopes conservatively at tile resolution.
    height, width = free.shape
    x, y = target
    if type(x) is not int or type(y) is not int or not (0 <= x < width and 0 <= y < height and free[y, x]):
        raise ValueError("目标必须位于可用格点")
    mode = options.active
    pairs = shortcut_pairs(shortcuts, free) if mode["shortcut"] else ()
    platform = (support(kind) if mode["platform"] else np.zeros_like(free)).astype(float)
    v = (free & v_seed & mode["beam"]).astype(float)
    h = (free & h_seed & mode["beam"]).astype(float)
    if mode["kernel"]:
        if mode["platform"]:
            platform = influence(platform.astype(bool), free, p.platform_width, p.platform_height, upwards=True)
        if mode["beam"]:
            v = influence(v.astype(bool), free, p.beam_width, p.beam_height)
            h = influence(h.astype(bool), free, p.beam_width, p.beam_height)
    decay = p.decay / (1 + p.platform_retention*platform + p.beam_retention*np.maximum(v, h))
    coefficients = {}
    if options.preset >= "D3":
        bias = p.gravity_bias*gravity if mode["gravity"] else 0
        for name, (dx, dy) in DIRECTIONS.items():
            # Row i queries neighbor i+d, corresponding to motion from i toward i+d.
            mask = free & shift(free, -dx, -dy)
            base = p.horizontal if dx else p.vertical * np.exp(-dy*bias)
            terrain_gain = p.platform_gain*platform + p.beam_gain*h if dx else p.beam_gain*v
            face_gain = (terrain_gain + shift(terrain_gain, -dx, -dy)) / 2
            coefficients[name] = mask * base * (1 + face_gain)
        potential, connected, residual, nodes = diffuse(free, target, coefficients, decay, pairs)
        diagnostics = {"solver": "sparse_lu", "iterations": None, "residual": residual,
                       "converged": residual <= p.tolerance, "tolerance": p.tolerance,
                       "connected": int(connected.sum()),
                       "connected_nodes": nodes, "shortcut_pairs": len(pairs),
                       "numeric_zeros": int(np.count_nonzero(connected & (potential == 0)))}
    else:
        yg, xg = np.indices(free.shape)
        match options.preset:
            case "D0":
                distance = np.hypot(xg-x, yg-y)
            case "D1":
                distance = p.weight_x*abs(xg-x) + p.weight_y*abs(yg-y)
            case "D2":
                distance = distances(free, target)
        potential = np.exp(-distance/p.distance_scale)
        decay[:] = np.nan
        diagnostics = {"solver": "distance", "iterations": None, "residual": None, "converged": None,
                       "numeric_zeros": int(np.count_nonzero(free & np.isfinite(distance) & (potential == 0)))}
    potential[~free] = np.nan
    for array in (platform, v, h, decay, *coefficients.values()):
        array[~free] = np.nan
    diagnostics["solve_ms"] = (perf_counter() - started) * 1000
    return Result(potential, platform, v, h, coefficients, decay, diagnostics, pairs)
