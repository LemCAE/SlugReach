"""Independent replications, controlled capacity and matched extra imitation."""

import argparse
import json
from time import perf_counter

import torch
from torch.nn import functional as F

from . import course, models, ppo, study
from .core import ROOT, batch, digest, learn, native, trials


def configs():
    for seed in (23, 47):
        for arm, k in (("single", 1), ("mixed", "mixed"), ("weighted", 2)):
            yield (
                arm + str(seed),
                dict(arm="timed", seed=seed, k=k, weighted=arm == "weighted"),
                study.TIMING,
            )
        for arm in ("goal", "d0", "d8", "d9", "log"):
            yield arm + str(seed), dict(arm=arm, seed=seed), study.FIELD
        for arm in ("active", "uniform", "recovery"):
            yield arm + str(seed), dict(arm="timed", seed=seed, extra=arm), None
        yield "long" + str(seed), dict(arm="timed", seed=seed, epochs=48), None
    for n in (4, 16, 32, 64):
        yield "small" + str(n), dict(arm="small", n=n), None


def continue_bc(train):
    """Match PPO Adam step count starting from exactly the same policy."""
    path = ROOT / "continued.pt"
    net, cfg = learn.load("timed11")
    if not train:
        saved = torch.load(path, weights_only=True)
        net.load_state_dict(saved["model"])
        if len(saved["meta"]["curve"]) != 196:
            raise ValueError("Incomplete matched BC")
        tasks = [d["case"] for d in trials("test") if d["case"]["skill"] in ppo.COURSE]
        batch("continued-test", tasks, lambda c: learn.controller(net, "timed", c), course)
        return
    torch.manual_seed(11)
    start = perf_counter()
    ds = [d for d in models.data(64, None, None) if d["case"]["skill"] in ppo.COURSE]
    x, y, _ = [torch.cat(col) for col in zip(*(models.sequence(d, "timed", 2) for d in ds))]
    config = dict(
        base="timed11",
        dataset=digest([d["case"] for d in ds]),
        decisions=len(y),
        seed=11,
        batch=128,
        lr=0.0002,
        steps_per_round=12,
        course=ppo.COURSE,
    )
    opt = torch.optim.Adam(net.parameters(), lr=config["lr"])
    curve = []
    elapsed = 0
    if path.exists():
        cp = torch.load(path, weights_only=True)
        if cp["meta"]["config"] != config:
            raise ValueError(path)
        net.load_state_dict(cp["model"])
        opt.load_state_dict(cp["opt"])
        torch.set_rng_state(cp["rng"])
        elapsed, curve = cp["meta"]["seconds"], cp["meta"]["curve"]
    for i in range(len(curve), 196):
        losses = []
        for j in range(12):
            ids = torch.randint(len(y), (128,))
            loss = F.cross_entropy(net(x[ids])[0], y[ids])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()
            losses.append(loss.item())
        curve.append(sum(losses) / len(losses))
        if (i + 1) % 4 == 0:
            meta = dict(
                config=config,
                curve=curve,
                seconds=elapsed + perf_counter() - start,
                commit=native.revision(),
            )
            torch.save(
                dict(meta=meta, model=net.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state()),
                path.with_suffix(".tmp"),
            )
            path.with_suffix(".tmp").replace(path)
            path.with_suffix(".json").write_text(json.dumps(meta))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["fit", "evaluate", "select", "noid"])
    mode = p.parse_args().mode
    if mode == "noid":
        models.fit("noid", "noid")
        return
    if mode == "select":
        for name in ("long", "size32", "aggregate", "active", "mixed"):
            models.evaluate(name, "valid", study.TIMING if name == "mixed" else None)
        return
    continue_bc(mode == "fit")
    for name, cfg, subset in configs():
        if mode == "fit":
            models.fit(name, **cfg)
        else:
            models.evaluate(name, "test", subset)
            if subset == study.TIMING:
                study.metrics(name, subset)


if __name__ == "__main__":
    main()
