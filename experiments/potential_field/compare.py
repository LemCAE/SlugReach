"""Reproduce targeted comparisons and write aggregate observations as JSON."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path
import json
import platform

import numpy as np
import scipy

from . import synthetic
from .maps import DEFAULT_MAPS, SlugGPS
from .model import DIRECTIONS, PRESETS, Options, distances, generate, quotient_grid, shift


REAL = ("white/SU/SU_A20", "white/SB/SB_H02", "white/LF/LF_H01", "white/DS/DS_B04",
        "downpour-artificer/DM/DM_AI")
SHORTCUT_REAL = {
    "white/HI/HI_A23": (15, 30),
    "white/DS/DS_C01": (40, 96),
    "white/CC/CC_C09": (3, 18),
    "white/SU/SU_A20": (3, 2),
}


def observe(room, result, key):
    values = result.potential
    finite = np.isfinite(values)
    positive = finite & (values > 0)
    metrics = {
        **result.diagnostics, "free": int(finite.sum()),
        "masked": int((~finite).sum()), "zeros": int((finite & (values == 0)).sum()),
        "positive_below_1e-12": int((positive & (values < 1e-12)).sum()),
        "min_positive": float(values[positive].min()), "median_free": float(np.median(values[finite])),
    }
    if key >= "D3":
        neighbors = np.maximum.reduce([shift(np.nan_to_num(values), dx, dy)
                                       for dx, dy in DIRECTIONS.values()])
        x, y = room.target
        if result.coupled_shortcuts:
            _, nodes = quotient_grid(finite, room.target, result.coupled_shortcuts)
            has_higher = np.zeros(values.size, dtype=bool)
            np.logical_or.at(has_higher, nodes[positive], (values < neighbors)[positive])
            has_higher[nodes[y, x]] = True  # Exempt the whole target group.
            maxima = np.unique(nodes[positive & ~has_higher[nodes]])
            metrics["positive_non_target_maxima"] = int(maxima.size)
        else:
            violation = positive & (values >= neighbors)
            violation[y, x] = False
            metrics["positive_non_target_maxima"] = int(violation.sum())
    return metrics


def evaluate(room):
    results = {key: generate(*room.geometry(), room.target, room.gravity, Options(key))
               for key in PRESETS if key != "D9"}
    samples = {}
    if room.key == "lab/wall":
        samples = {"across_wall": {key: float(r.potential[14, 30]) for key, r in results.items()},
                   "at_gap": {key: float(r.potential[24, 32]) for key, r in results.items()}}
    if room.key == "lab/u":
        samples = {"farther_euclidean_inside": {key: float(r.potential[17, 31]) for key, r in results.items()},
                   "nearer_euclidean_outside": {key: float(r.potential[7, 19]) for key, r in results.items()}}
    if room.key == "lab/flat":
        samples = {"above_below_ratio": {key: float(r.potential[20, 56] / r.potential[8, 56])
                                         for key, r in results.items()}}
    if room.key == "lab/hanging":
        samples = {key: {"platform_above": float(r.platform[19, 32]),
                         "beam_below": float(r.vertical_beam[16, 32]),
                         "side_of_beam": float(r.vertical_beam[16, 36]),
                         "beam_across_platform": float(r.vertical_beam[19, 32])}
                   for key, r in results.items()}
    if room.key in {"lab/spacing", "lab/three-high", "lab/three-low", "white/DS/DS_B04"}:
        gap = room.provenance["spacing"] if room.key == "lab/spacing" else 10
        poles = (43-2*gap, 43-gap, 43)
        y = 16
        if room.key == "white/DS/DS_B04":
            poles, y = (31, 42, 54), 27
        samples = {}
        for key, result in results.items():
            line = result.potential[y]
            deficits = []
            for left, right in zip(poles[:-1], poles[1:]):
                segment = line[left:right+1]
                if not np.all(np.isfinite(segment) & (segment > 0)):
                    deficits.append(None)
                    continue
                segment = np.log10(segment)
                expected = np.linspace(segment[0], segment[-1], len(segment))
                deficits.append(float(np.max(expected - segment)))
            samples[key] = {"cross_section_y": y, "pole_x": poles,
                            "v_by_x": np.where(np.isfinite(line), line, None).tolist(),
                            "gap_log10_deficit": deficits}
    return {"key": room.key, "provenance": room.provenance,
            "size": list(room.indices.shape[::-1]), "target": room.target, "gravity": room.gravity,
            "solvers": {key: observe(room, result, key) for key, result in results.items()}, "samples": samples}


def compare_shortcuts(room, repeats=5):
    pairs = [link["endpoints"] for link in room.shortcuts]
    args = (*room.geometry(), room.target, room.gravity)
    samples = {"D8": [], "D9": []}
    for _ in range(repeats):
        for key in samples:
            samples[key].append(generate(*args, Options(key), shortcuts=pairs))
    baseline, merged = samples["D8"][-1], samples["D9"][-1]
    disabled = generate(*args, Options("D9", shortcut=False), shortcuts=pairs)
    connections = []
    free = np.isfinite(baseline.potential)

    def at(result, cell):
        x, y = cell
        return float(result.potential[y, x])

    for link in room.shortcuts:
        a, b = link["endpoints"]
        x, y = b
        distance = distances(free, a)[y, x]
        connections.append({
            **link, "ordinary_path_tiles": int(distance) if np.isfinite(distance) else None,
            **{key: {"endpoints": [at(result, c) for c in link["endpoints"]],
                     "openings": [at(result, c) for c in link["openings"]]}
               for key, result in (("D8", baseline), ("D9", merged))},
        })
    probes = {}
    if room.key in {"lab/shortcut-detour", "lab/shortcut-terrain"}:
        for x in (9, 30, 44, 51, 52, 53):
            probes[f"{x},12"] = {key: at(results[-1], (x, 12)) for key, results in samples.items()}
    return {
        "key": room.key, "target": room.target, "size": list(room.indices.shape[::-1]), "gravity": room.gravity,
        "provenance": room.provenance, "disabled_equal": np.array_equal(baseline.potential, disabled.potential, equal_nan=True),
        "endpoint_max_abs_difference": max((abs(e["D9"]["endpoints"][0] - e["D9"]["endpoints"][1])
                                            for e in connections), default=0.),
        "unchanged_without_connections": np.array_equal(baseline.potential, merged.potential, equal_nan=True) if not pairs else None,
        "connections": connections, "probes": probes,
        "solvers": {key: {**observe(room, results[-1], key),
                          "median_solve_ms": float(np.median([r.diagnostics["solve_ms"] for r in results]))}
                    for key, results in samples.items()},
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--maps", type=Path, default=DEFAULT_MAPS)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--shortcuts", action="store_true", help="Run the focused D8/D9 topology comparison")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.shortcuts:
        rooms = [synthetic.room(case) for case in synthetic.CASES if case.startswith("shortcut-") or case == "flat"]
    else:
        rooms = [synthetic.room(case) for case in synthetic.CASES if case != "spacing" and not case.startswith("shortcut-")]
        rooms += [synthetic.room("spacing", spacing) for spacing in (4, 8, 12, 18)]
    if not args.synthetic_only:
        maps = SlugGPS(args.maps)
        rooms += ([replace(maps.room(key), target=target) for key, target in SHORTCUT_REAL.items()]
                  if args.shortcuts else [maps.room(key) for key in REAL])
    report = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
              "rooms": [(compare_shortcuts if args.shortcuts else evaluate)(room) for room in rooms]}
    if args.output is None:
        name = "shortcut-comparison.json" if args.shortcuts else "comparison.json"
        args.output = Path("outputs/potential-field") / name
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(f"{len(rooms)} rooms × {2 if args.shortcuts else len(PRESETS) - 1} presets → {args.output}")


if __name__ == "__main__":
    main()
