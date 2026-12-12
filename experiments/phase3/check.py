"""Recorded input parity across builds and exact offline checkpoint continuation."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from . import course, models
from .core import ENDPOINT, ROOT, RainWorldEnvironment, read, record, run, trials


def resume():
    with TemporaryDirectory() as root, patch.object(models, "MODELS", Path(root)):
        with patch.object(models, "data", return_value=list(trials("train"))[:20]):
            a, _ = models.fit("full", "gru", epochs=8)
            models.fit("part", "gru", epochs=4)
            b, _ = models.fit("part", "gru", epochs=8)
            for name, param in a.state_dict().items():
                torch.testing.assert_close(param, b.state_dict()[name], rtol=0, atol=0)
            states = [torch.load(Path(root) / (n + ".pt"), weights_only=True) for n in ("full", "part")]
            torch.testing.assert_close(states[0]["opt"], states[1]["opt"], rtol=0, atol=0)
            torch.testing.assert_close(states[0]["rng"], states[1]["rng"], rtol=0, atol=0)
            (ROOT / "resume.json").write_text(
                json.dumps(dict(equal=True, epochs=8, split=4, arm="gru", curve=states[0]["curve"]))
            )


def parity(repeat=False):
    rows = []
    if not repeat and ENDPOINT.parent.name != "water-bridge":
        raise RuntimeError("Set SLUGREACH_P3_WATER=1")
    label = (
        ("within-water" if ENDPOINT.parent.name == "water-bridge" else "within-main")
        if repeat
        else "parity"
    )
    with RainWorldEnvironment(ENDPOINT) as env:
        env.set_mode("training")
        group = "parity" if label == "within-water" else "test"
        for d in list(trials(group))[:20]:
            c = d["case"]
            path = ROOT / label / (c["room"] + ".json.gz")
            if not path.exists():
                actions = [t["action"] for t in d["steps"] if t["decision"] >= 0]
                fresh = run(env, c, course, lambda c, s, h: actions[len(h)], budget=len(actions))
                if ENDPOINT.parent.name == "water-bridge" and "air_in_lungs" not in fresh["initial"]:
                    raise ValueError("Missing protocol fields")
                fresh["index"] = len(rows)
                record(path, fresh)
            new = read(path)

            def frames(d):
                return [f["chunks"] for t in d["steps"] for f in t["frames"] if f]

            a, b = frames(d), frames(new)
            rows.append(
                dict(
                    skill=c["skill"],
                    room=c["room"],
                    exact=a == b,
                    first_diff=next((j for j, (u, v) in enumerate(zip(a, b), 1) if u != v), None),
                    clock=[q["initial"]["game_clock"] for q in (d, new)],
                    water=[q["initial"]["water_level"] for q in (d, new)],
                    old=d["success_tick"],
                    new=new["success_tick"],
                    frames=new["frames"],
                )
            )
    (ROOT / (label + ".json")).write_text(json.dumps(rows, indent=2))
    print(label, sum(r["exact"] for r in rows), len(rows))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        {"parity": parity, "resume": resume, "within": lambda: parity(True)}[name]()
