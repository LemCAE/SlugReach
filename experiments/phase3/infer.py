"""Run a single directed target in a prepared arena, optionally retry after reset."""

import argparse
import json
import re

from . import advanced, aquatic, compose, exploration, models, ranking, selector
from .core import (
    ENDPOINT,
    ROOT,
    RainWorldEnvironment,
    explore,
    head,
    learn,
    real,
    record,
    run,
    skills,
)


def controllers(c, mode, model, *, model_dir=None):
    if mode == "diver":
        import torch

        net = aquatic.network()
        net.load_state_dict(torch.load(aquatic.DEST, weights_only=True)["model"])
        yield "diver", aquatic.diver(c, net)
        return
    if mode == "rank":
        for row in ranking.rank(c, ranking.load(), True)[:2]:
            yield row, explore.option_policy(row["option"], c)
        return
    net, cfg = models.load(model, model_dir=model_dir)
    if mode == "compose":
        yield (
            mode,
            compose.Compose(c["room"], c["goal"], net, cfg, compose.load_diver(), c["limit"] // 2),
        )
        return
    if mode == "base":
        if c["skill"] not in skills.SKILLS:
            raise ValueError("base requires a registered skill")
        if cfg["k"] != 2:
            raise ValueError("Use models.evaluate for timing comparisons")
        yield model, models.Control(c, net, cfg)
        return
    if mode in ("joint", "A3", "A4"):
        tag = "A4" if mode == "joint" else mode
        yield tag, exploration.policy(c, tag, net, cfg)
        if mode != "joint":
            return
        mode = "topology"
    choose = selector.load() if mode == "learned" else None
    yield mode, advanced.factory(mode, net, cfg, choose)(c)


def solve(c, folder, mode="joint", model=None, *, root=ROOT, endpoint=ENDPOINT, model_dir=None):
    model = model or ("active" if mode == "base" else "timed")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", folder) or not re.fullmatch(r"[a-zA-Z0-9_-]+", model):
        raise ValueError("Use a plain name")
    dest = root / ("infer-" + folder)
    if not re.fullmatch("LAB_[A-Z0-9_]+", c["room"]):
        raise ValueError("Expected an arena name")
    grid = learn.layout(c["room"])[0]
    for x, y in (c["spawn"], c["goal"]):
        if not (0 <= x < grid.shape[1] and 0 <= y < grid.shape[0]) or grid[y, x] not in (0, 3):
            raise ValueError("Select a free cell")
    if c["limit"] <= 0:
        raise ValueError("Positive budget required")
    dest.mkdir(exist_ok=False)
    attempts = []
    with RainWorldEnvironment(endpoint) as env:
        env.set_mode("training")
        for i, (label, ctrl) in enumerate(controllers(c, mode, model, model_dir=model_dir)):
            d = run(env, c, real, ctrl)
            if hasattr(ctrl, "log"):
                for step, info in zip(
                    (s for s in d["steps"] if s["decision"] >= 0), ctrl.log, strict=True
                ):
                    step["control"] = info
            d.update(index=i, method=mode, option=label, model=model)
            path = dest / f"{i}.json.gz"
            record(path, d)
            final = d["steps"][-1]["frames"][-1]
            attempts.append(
                dict(
                    file=path.name,
                    status=d["status"],
                    hit=d["success_tick"],
                    decisions=d["decisions"],
                    frames=d["frames"],
                    option=label,
                    head=head(final) if final else None,
                    diagnostic=d["diagnostic"],
                )
            )
            (dest / "result.json").write_text(json.dumps(attempts, indent=2))
            if d["success"]:
                break
    return attempts


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("room")
    p.add_argument("--spawn", type=int, nargs=2, required=True)
    p.add_argument("--goal", type=int, nargs=2, required=True)
    p.add_argument("--seed", type=int, default=431)
    p.add_argument("--limit", type=int, default=100, help="K2 decisions per attempt")
    p.add_argument(
        "--mode",
        default="joint",
        choices=["joint", "A3", "A4", "topology", "learned", "base", "rank", "diver", "compose"],
    )
    p.add_argument("--skill", default="goal")
    p.add_argument("--model")
    a = vars(p.parse_args())
    print(json.dumps(solve(a, a.pop("folder"), a.pop("mode"), a.pop("model")), indent=2))
