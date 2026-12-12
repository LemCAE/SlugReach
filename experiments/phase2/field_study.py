"""Offline diagnostics of the ten existing presets and native trajectory alignment."""
import argparse
from collections import deque
from dataclasses import asdict
from hashlib import sha256
import json
from math import floor
from pathlib import Path
import platform
import subprocess
import tracemalloc

import numpy as np
import scipy
from scipy.stats import spearmanr

from experiments.potential_field import synthetic
from experiments.potential_field.compare import SHORTCUT_REAL, observe
from experiments.potential_field.maps import DEFAULT_MAPS, SlugGPS
from experiments.potential_field.model import DIRECTIONS, PRESETS, Options, Parameters, generate, shift
from .fields import directed_field, field, grid
from .native import ROOMS, ROOT, head, read


def reference(free, target, pairs):
    """Zero-one BFS. A topology diagnostic, not a player reachability predicate."""
    pipes = {}
    for a, b in pairs:
        pipes.setdefault(a, []).append(b)
        pipes.setdefault(b, []).append(a)
    q = deque([target])
    d = np.full(free.shape, np.inf)
    d[target[::-1]] = 0
    while q:
        x, y = q.popleft()
        for u, v in pipes.get((x, y), []):
            if d[v, u] > d[y, x]:
                d[v, u] = d[y, x]
                q.appendleft((u, v))
        for dx, dy in DIRECTIONS.values():
            u, v = x+dx, y+dy
            if (0 <= u < free.shape[1] and 0 <= v < free.shape[0]
                    and free[v, u] and d[v, u] > d[y, x]+1):
                d[v, u] = d[y, x]+1
                q.append((u, v))
    return d


def landscape(result, d, k):
    p = np.nan_to_num(result.potential)
    mask = np.isfinite(d) & (d > 0) & (k != 4)
    ns = np.stack([shift(p, dx, dy) for dx, dy in DIRECTIONS.values()])
    closer = np.stack([shift(np.where(np.isfinite(d), d+1, 0), dx, dy)
                        for dx, dy in DIRECTIONS.values()])
    best = ns.max(axis=0)
    progressing = ((ns >= best*(1-1e-10)) & (closer > 0) & (closer <= d)).any(axis=0)
    # Local curvature of log potential, over complete positive triplets.
    bends = []
    for a, b in ((ns[0], ns[1]), (ns[2], ns[3])):
        m = mask & (a > 0) & (p > 0) & (b > 0)
        bends.extend(np.abs(np.log(a[m])+np.log(b[m])-2*np.log(p[m])))
    return dict(cells=int(mask.sum()), stalled=int((mask & (p >= best)).sum()),
                wrong=int((mask & (p < best) & ~progressing).sum()),
                below=int((mask & (p < 1e-12)).sum()),
                near_mean=float(p[d == 1].mean()),
                log_curvature_p90=float(np.quantile(bends, .9)))


def solve_case(r):
    k, v, h = r.geometry()
    pairs = [link["endpoints"] for link in r.shortcuts]
    d = reference(np.isin(k, (0, 3, 4)), r.target, pairs)
    data = {}
    for name in PRESETS:
        def solve():
            return generate(k, v, h, r.target, r.gravity, Options(name), shortcuts=pairs)

        result = solve()
        times = [result.diagnostics["solve_ms"]] + [solve().diagnostics["solve_ms"] for _ in range(2)]
        tracemalloc.start()
        solve()
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        p = result.potential
        data[name] = dict(observe(r, result, name), **landscape(result, d, k),
                          peak_bytes=peak, times_ms=times,
                          pipe_deltas=[float(abs(p[a[::-1]]-p[b[::-1]])) for a, b in pairs])
    return dict(key=r.key, target=r.target, gravity=r.gravity, shape=k.shape, pairs=pairs,
                hash=r.provenance.get("terrain_sha256"), metrics=data)


def stability():
    r = synthetic.room("shortcut-terrain")
    k, v, h = r.geometry()
    pairs = [link["endpoints"] for link in r.shortcuts]
    base = k, v, h, pairs, 1.
    results = {}
    for i in range(10):
        p = field(base, r.target, i)

        def transform(geom, point):
            edges = [(point(a), point(b)) for a, b in pairs]
            return field((*geom, edges, 1.), point(r.target), i)

        mirror = transform([a[:, ::-1] for a in base[:3]], lambda t: (k.shape[1]-1-t[0], t[1]))
        translated = transform([np.pad(a, ((3, 1), (5, 2)), constant_values=j == 0)
                                for j, a in enumerate(base[:3])], lambda t: (t[0]+5, t[1]+3))
        triple = transform([a.repeat(3, axis=0).repeat(3, axis=1) for a in base[:3]],
                           lambda t: (3*t[0]+1, 3*t[1]+1))
        q = triple[1::3, 1::3]
        valid = (p > 0) & (q > 0)
        results[f"D{i}"] = dict(mirror=float(abs(p-mirror[:, ::-1]).max()),
                                 translated=float(abs(p-translated[3:-1, 5:-2]).max()),
                                 scaled_rho=float(spearmanr(p[valid], q[valid]).statistic),
                                 scaled_median_log10=float(np.median(abs(np.log10(p[valid]/q[valid])))))
    return results


def mechanisms():
    k = np.zeros((33, 43), dtype=int)
    v = k == 1
    v[16, 21] = True
    data = {}
    for name in PRESETS:
        r = generate(k, v, k == 1, (35, 16), 1., Options(name))
        off = generate(k, k == 1, k == 1, (35, 16), 1., Options(name))
        ratios = []
        for gravity in (0., .45, 1.):
            p = generate(k, k == 1, k == 1, (21, 16), gravity, Options(name)).potential
            ratios.append(float(p[22, 21]/p[10, 21]))
        data[name] = dict(kernel_x=r.vertical_beam[16, 21:33].tolist(),
                          kernel_y=r.vertical_beam[16:23, 21].tolist(),
                          side_ratio=float(r.potential[16, 25]/off.potential[16, 25]),
                          gravity_ratios=ratios)
    return data


def one_way():
    r = synthetic.room("shortcut-sealed")
    g = (*r.geometry(), [], 1.)
    a, b = r.shortcuts[0]["endpoints"]
    return {name: [float(p[12, 52]), float(p[13, 52]), float(p[19, 52])]
            for name, p in (("D0", field(g, r.target, 0)), ("D8", field(g, r.target, 8)),
                            ("D9", field((*g[:3], [(a, b)], 1.), r.target, 9)),
                            ("forward", directed_field(g, r.target, [(a, b)])),
                            ("reverse", directed_field(g, r.target, [(b, a)])))}


def summary(cases):
    out = {}
    for name in PRESETS:
        rows = [c["metrics"][name] for c in cases]
        row = {key: sum(m[key] for m in rows) for key in ("cells", "stalled", "wrong", "below")}
        row.update(median_ms=float(np.median([np.median(m["times_ms"]) for m in rows])),
                   max_kib=max(m["peak_bytes"] for m in rows)/1024,
                   near=float(np.mean([m["near_mean"] for m in rows])),
                   bend=float(np.median([m["log_curvature_p90"] for m in rows])),
                   max_residual=max(m["residual"] or 0. for m in rows),
                   max_delta=max([x for m in rows for x in m["pipe_deltas"]], default=None))
        out[name] = row
    return out


def trajectory_samples(trace, free):
    """Sample controlled frames only, retaining ticks to identify gaps."""
    height, width = free.shape
    samples = []
    omitted = dict(shortcut=0, masked=0)
    for step in trace["steps"]:
        if step["decision"] < 0:
            continue
        for frame in step["frames"]:
            tick = frame["tick"]
            if tick > trace["success_tick"]:
                continue
            if frame["shortcut"]:
                omitted["shortcut"] += 1
                continue
            x, y = (floor(v) for v in head(frame))
            if not (0 <= x < width and 0 <= y < height and free[y, x]):
                omitted["masked"] += 1
                continue
            samples.append((tick, x, y))
    return samples, omitted


def trajectory_metrics(p, samples):
    ticks, x, y = np.asarray(samples, dtype=int).T
    values = p[y, x]
    rho = (float(spearmanr(ticks, values).statistic)
           if len(values) > 1 and np.ptp(values) > 0 else None)
    changes = np.diff(values)[np.diff(ticks) == 1]
    return dict(rho=rho, start=float(values[0]), finish=float(values[-1]),
                rising=int((changes > 0).sum()), falling=int((changes < 0).sum()),
                unchanged=int((changes == 0).sum()))


def trajectory_study(traces, rooms):
    trials = []
    for path in sorted(traces.glob("*.json.gz")):
        trace = read(path)
        case = trace["case"]
        row = dict(skill=case["skill"], room=case["room"], goal=case["goal"],
                   file=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                   terrain=trace["terrain"], game=trace["game"], commit=trace["commit"],
                   success_tick=trace["success_tick"], end=trace["end"])
        trials.append(row)
        if not trace["success"]:
            continue
        room = rooms / (case["room"] + ".txt")
        geom = grid(room)
        gravity = trace["initial"]["gravity"]
        if any(frame["gravity"] != gravity for step in trace["steps"] for frame in step["frames"]):
            raise ValueError(f"Time-varying gravity in {path}")
        samples, omitted = trajectory_samples(trace, np.isin(geom[0], (0, 3, 4)))
        if not samples:
            raise ValueError(f"No usable position samples in {path}")
        scores = {}
        for name in PRESETS:
            p = field((*geom[:4], gravity), case["goal"], int(name[1:]))
            metrics = trajectory_metrics(p, samples)
            metrics["mouth_potentials"] = [[float(p[y, x]) for x, y in pair] for pair in geom[3]]
            scores[name] = metrics
        row.update(gravity=gravity, room_sha256=sha256(room.read_bytes()).hexdigest(),
                   pairs=geom[3], sampled_frames=len(samples), omitted=omitted, metrics=scores)
    if not trials:
        raise ValueError(f"No native traces in {traces}")
    aggregate = {}
    for name in PRESETS:
        rows = [row["metrics"][name] for row in trials if "metrics" in row]
        rhos = [item["rho"] for item in rows if item["rho"] is not None]
        aggregate[name] = dict(n=len(rows), defined_rho=len(rhos),
                               median_rho=float(np.median(rhos)) if rhos else None,
                               finish_above_start=sum(item["finish"] > item["start"] for item in rows),
                               trials_with_falling=sum(item["falling"] > 0 for item in rows),
                               **{k: sum(item[k] for item in rows) for k in ("rising", "falling", "unchanged")})
    return dict(trials=trials, aggregate=aggregate)


def study(maps):
    cases = [solve_case(synthetic.room(key)) for key in synthetic.CASES]
    source = SlugGPS(maps)
    real = []
    for key, target in SHORTCUT_REAL.items():
        r = source.room(key)
        r.target = target
        real.append(solve_case(r))
    return dict(parameters=asdict(Parameters()), snapshot=source.hash,
                synthetic=summary(cases), real=summary(real), cases=cases+real,
                stability=stability(), mechanisms=mechanisms(), directed=one_way())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, default=DEFAULT_MAPS)
    parser.add_argument("--traces", type=Path, default=ROOT / "pilot2")
    parser.add_argument("--rooms", type=Path, default=ROOMS)
    parser.add_argument("--out", type=Path, default=Path("outputs/phase2/fields"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = study(args.maps)
    report.update(trajectory=trajectory_study(args.traces, args.rooms),
                  python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  git=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    path = args.out / "comparison.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
