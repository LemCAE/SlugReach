"""Train masked episode batches and deploy the same encoder frame by frame."""

import json
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from . import course
from .core import ROOT, batch, digest, learn, native, trials

MODELS = ROOT / "models"
TIMING = "jump pounce transfer wall throw shore flip slide roll".split()
SCHEMA = "p3-seq-v1"


class Features(learn.Encode):
    def __init__(self, c, arm):
        self.noid = arm == "noid"
        super().__init__(c, "timed" if arm in ("timed", "small", "noid") else "padded")
        if arm == "goal":
            self.grid.fill(0)
        if arm in ("d0", "d8", "d9", "log"):
            p = learn.potential(c["room"], tuple(c["goal"]), 9 if arm == "log" else int(arm[1]))
            if arm == "log":
                # Distinguish masked/disconnected zeros from small positive values.
                p = np.where(p > 0, 1 / (1 - np.log(np.maximum(p, 1e-300))), 0)
            self.grid[5] = np.pad(p, 3)
        if arm == "wide":
            self.wide = np.pad(self.grid[:5], ((0, 0), (3, 3), (3, 3)))

    def __call__(self, s, h, skill=None):
        x = super().__call__(s, h, "walk" if self.noid else skill)
        if hasattr(self, "wide"):
            a, b = map(int, native.head(s))
            patch = self.wide[:, b : b + 13 : 2, a : a + 13 : 2]
            if patch.shape == (5, 7, 7):
                x[-294:-49] = patch.ravel()
        return x


class Policy(nn.Module):
    def __init__(self, size, arm):
        super().__init__()
        width, hidden = (48, 32) if arm == "small" else (128, 96)
        self.first = nn.Linear(size, width)
        self.memory = nn.GRU(width, 64, batch_first=True) if arm == "gru" else nn.Linear(width, hidden)
        self.out = nn.Linear(64 if arm == "gru" else hidden, 72)

    def forward(self, x, state=None):
        z = self.first(x).relu()
        if isinstance(self.memory, nn.GRU):
            z, state = self.memory(z, state)
        else:
            z = self.memory(z).relu()
        return self.out(z), state


def task(c):
    return dict(c, skill="swim") if c["skill"] in course.WATER else c


def repeat(s, a, h):
    return (
        1
        if (
            s["can_wall_jump"]
            or s["charge"]
            or a["jump"]
            or a["throw_item"]
            or "Beam" in s["animation"]
            or (h and h[-1][1]["jump"])
        )
        else 2
    )


def sequence(d, arm, k):
    encode = Features(task(d["case"]), arm)
    h, xs, ys, weights = [], [], [], []
    skip = 0
    s = d["initial"]
    for step in d["steps"]:
        a = step["action"]
        for frame in step["frames"]:
            if step["decision"] >= 0:
                if not skip:
                    if step["decision"] >= d["case"].get("switch", 0):
                        xs.append(encode(s, h))
                        ys.append(learn.KEYS.index(a))
                        edge = any(
                            a[key] != s["requested"][key] for key in ("jump", "throw_item", "grab")
                        )
                        weights.append(5.0 if edge else 1.0)
                    skip = repeat(s, a, h) if k == "mixed" else k
                    h.append((s, a))
                skip -= 1
            s = frame
    return torch.from_numpy(np.stack(xs)), torch.tensor(ys), torch.tensor(weights)


def data(n, only, extra):
    ds = [d for d in trials("train") if d["case"]["ordinal"] < n]
    if extra:
        ds.extend(trials(extra))
    return [
        d
        for d in ds
        if d["success"]
        and (not only or d["case"]["skill"] == only)
        and d["case"].get("switch", 0) < d["decisions"]
    ]


def fit(name, arm="local", seed=11, n=64, k=2, epochs=24, weighted=False, extra=None, only=None,
        *, model_dir=None):
    start = perf_counter()
    torch.manual_seed(seed)
    ds = data(n, only, extra)
    if not ds:
        raise ValueError("No successful demonstrations match the training selection")
    seq = [sequence(d, arm, k) for d in ds]
    size = seq[0][0].size(-1)
    net = Policy(size, arm)
    opt = torch.optim.Adam(net.parameters(), lr=0.003)
    signature = digest([(d["case"], d["environment"], d["decisions"]) for d in ds])
    config = dict(
        schema=SCHEMA,
        arm=arm,
        seed=seed,
        name=name,
        n=n,
        k=k,
        weighted=weighted,
        extra=extra,
        only=only,
        size=size,
        dataset=signature,
        actions=learn.KEYS,
        lr=0.003,
        batch=16,
        episodes=len(seq),
        decisions=sum(len(t[1]) for t in seq),
        parameters=sum(p.numel() for p in net.parameters()),
    )
    model_dir = MODELS if model_dir is None else model_dir
    model_dir.mkdir(exist_ok=True, parents=True)
    dest = model_dir / (name + ".pt")
    curve = []
    elapsed = 0
    if dest.exists():
        old = torch.load(dest, weights_only=True)
        if old["config"] != config:
            raise ValueError("Changed training data/config " + name)
        net.load_state_dict(old["model"])
        opt.load_state_dict(old["opt"])
        torch.set_rng_state(old["rng"])
        curve, elapsed = old["curve"], old["seconds"]
    meta = None
    for epoch in range(len(curve), epochs):
        total = correct = count = 0
        for ids in torch.randperm(len(seq)).split(16):
            x, y, w = [
                pad_sequence(col, batch_first=True, padding_value=pad)
                for col, pad in zip(zip(*(seq[i] for i in ids)), (0, -100, 0))
            ]
            logits, _ = net(x)
            valid = y != -100
            loss = F.cross_entropy(logits[valid], y[valid], reduction="none")
            if weighted:
                loss = loss * w[valid]
            opt.zero_grad()
            loss.mean().backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            total += loss.detach().sum().item()
            count += loss.numel()
            correct += (logits.argmax(-1) == y).sum().item()
        curve.append([epoch + 1, total / count, correct / count])
        if (epoch + 1) % 4 == 0 or epoch + 1 == epochs:
            meta = dict(
                config=config,
                curve=curve,
                seconds=elapsed + perf_counter() - start,
                commit=native.revision(),
            )
            torch.save(
                dict(meta, model=net.state_dict(), opt=opt.state_dict(), rng=torch.get_rng_state()),
                dest.with_suffix(".tmp"),
            )
            dest.with_suffix(".tmp").replace(dest)
            print(name, curve[-1], flush=True)
            write_metadata(dest, meta)
    if meta is None and dest.exists() and model_dir != MODELS:
        write_metadata(dest, {key: old[key] for key in ("config", "curve", "seconds", "commit")})
    return net, config


def write_metadata(dest, meta):
    temp = dest.with_suffix(".json.part")
    temp.write_text(json.dumps(meta))
    temp.replace(dest.with_suffix(".json"))


def load(name, *, model_dir=None):
    directory = MODELS if model_dir is None else model_dir
    cp = torch.load(directory / (name + ".pt"), weights_only=True)
    cfg = cp["config"]
    if cfg["schema"] != SCHEMA or cfg["actions"] != learn.KEYS:
        raise ValueError(name)
    net = Policy(cfg["size"], cfg["arm"])
    net.load_state_dict(cp["model"])
    return net, cfg


class Control:
    def __init__(self, c, net, cfg):
        self.net, self.cfg = net, cfg
        self.encode = Features(task(c), cfg["arm"])
        self.state = None
        self.log = []

    @torch.no_grad()
    def __call__(self, c, s, h, skill=None):
        x = torch.from_numpy(self.encode(s, h, skill))[None, None]
        logits, self.state = self.net(x, self.state)
        prob = logits[0, 0].softmax(-1)
        a = learn.KEYS[int(prob.argmax())]
        self.duration = repeat(s, a, h)
        self.log.append(dict(skill=skill or self.encode.case["skill"], confidence=float(prob.max())))
        return a


def evaluate(name, split, filter_skills=None, *, root=None, endpoint=None, model_dir=None):
    net, cfg = load(name, model_dir=model_dir)
    k = cfg["k"]
    cases = [
        d["case"] for d in trials(split) if not filter_skills or d["case"]["skill"] in filter_skills
    ]
    if not cases:
        raise ValueError(f"No evaluation cases match {split}: {filter_skills}")
    if k != 2:
        cases = [dict(c, limit=c["limit"] * 2) for c in cases]
    batch(name + "-" + split, cases, lambda c: Control(c, net, cfg), course, k,
          root=root, endpoint=endpoint)


def screen():
    for arm in ("local", "timed", "gru"):
        fit(arm, arm)
        evaluate(arm, "valid")
    for name, k in (("single", 1), ("mixed", "mixed"), ("weighted", 2)):
        fit(name, "timed", k=k, weighted=name == "weighted")
        evaluate(name, "valid", TIMING)


if __name__ == "__main__":
    screen()
