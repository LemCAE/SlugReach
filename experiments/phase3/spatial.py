"""Field conditioning on native geometry. Preserve topology and residual diagnostics."""

import json

import numpy as np

from experiments.potential_field.model import Options, generate

from .core import ROOT, learn
from .rooms import freeze


def measure(c, v):
    kind, vert, horiz, pairs, g = learn.layout(c["room"])
    goal = tuple(c["goal"])
    r = generate(kind, vert, horiz, goal, g, Options("D" + str(v)), shortcuts=pairs)
    p = r.potential
    pos = p > 0
    y, x = np.indices(p.shape)
    radius = np.hypot(x - goal[0], y - goal[1])
    far = p[pos & (radius >= 20)]
    diff = []
    for plane in (p, p.T):
        a, b, d = plane[:-2], plane[1:-1], plane[2:]
        good = (a > 0) & (b > 0) & (d > 0)
        diff.extend(np.abs(np.log(a[good]) - 2 * np.log(b[good]) + np.log(d[good])))
    return dict(
        room=c["source"],
        version=v,
        width=p.shape[1],
        height=p.shape[0],
        goal=goal,
        zeros=int((p == 0).sum()),
        positive=int(pos.sum()),
        tiny=int((pos & (p < 1e-12)).sum()),
        far_median=float(np.median(far)) if len(far) else None,
        curvature=float(np.quantile(diff, 0.9)) if diff else None,
        **r.diagnostics,
    )


if __name__ == "__main__":
    rows = [measure(c, v) for c in freeze() for v in range(10)]
    (ROOT / "spatial.json").write_text(json.dumps(rows, allow_nan=False))
    print(len(rows))
