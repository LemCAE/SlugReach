"""Fixed-capacity skill-conditioned BC, expert relabelling and independent evaluation."""
import argparse
import json
from functools import lru_cache
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.e00.environment import ACTIONS, BODY_MODES, ANIMATIONS, one_hot
from simulator.bridge import normalize_action
from . import skills, fields
from .native import ROOT, ROOMS, batch, head, revision, trials

torch.set_num_threads(1)
KEYS = [normalize_action(dict(a, throw_item=t, grab=g)) for t in (False, True)
        for g in (False, True) for a in ACTIONS]
MODES = (*ANIMATIONS, "ClimbOnBeam", "HangFromBeam", "StandOnBeam", "DeepSwim")
SKILLS = tuple(skills.SKILLS)
SCHEMA = "dual-7x7-history-v1"
ARMS = {"goal": (False, None), "local": (True, None), "d0": (True, 0),
        "d8": (True, 8), "d9": (True, 9), "timed": (True, None), "padded": (True, None)}


@lru_cache(maxsize=200)
def layout(room):
    return fields.grid(ROOMS/room)


@lru_cache(maxsize=300)
def potential(room, goal, version):
    return fields.field(layout(room), goal, version)


def sample(array, x, y):
    return float(array[y, x]) if 0 <= y < len(array) and 0 <= x < array.shape[1] else 0.


class Encode:
    def __init__(self, case, arm):
        self.case = case
        self.timed = arm == "timed"
        self.padded = arm == "padded"
        local, version = ARMS[arm]
        room = case["room"]
        kind, v, h, _, _ = layout(room)
        p = np.zeros_like(kind, dtype=float) if version is None else potential(room, tuple(case["goal"]), version)
        planes = np.stack([kind == 1, kind == 3, kind == 4, v, h, p]).astype("f")
        if not local:
            planes[:5] = 0
        self.grid = np.pad(planes, ((0, 0), (3, 3), (3, 3)))

    def __call__(self, state, history, skill=None):
        x, y = head(state)
        ix, iy = int(x//1), int(y//1)
        gx, gy = self.case["goal"]
        body = [x-ix, y-iy, (gx+.5-x)/6, (gy+.5-y)/6, state["gravity"], state["shortcut"],
                state["has_water"], (state["water_level"]/20-y)/5 if state["has_water"] else 0,
                any(state["held"]), state["facing"], len(history)/30]
        for c in state["chunks"]:
            body.extend((c["position"]["x"]/20-x, c["position"]["y"]/20-y,
                         c["velocity"]["x"]/8, c["velocity"]["y"]/8,
                         c["contact_x"], c["contact_y"]))
        body.extend(state[key]/scale for key, scale in
                    (("can_jump", 5), ("can_wall_jump", 5), ("want_to_jump", 5),
                     ("charge", 20), ("jump_boost", 10)))
        for i in (1, 2, 4):
            a = history[-i][1] if len(history) >= i else normalize_action(None)
            body.extend([a["x"], a["y"], a["jump"], a["throw_item"]])
        body += one_hot(state["body_mode"], BODY_MODES) + one_hot(state["animation"], MODES)
        body += [3*f for f in one_hot(skill or self.case["skill"], SKILLS)]
        if self.timed:
            # Mark early decision boundaries, charge completion and approach
            # to a vertical target. No teacher state, room ID or action labels.
            body += [2.*(len(history) >= i) for i in range(1, 13)]
            body += [3.*(state["charge"] >= i) for i in (10, 16, 18, 20)]
            body += [2.*(gy-y <= i) for i in (-1, 0, .5, 1, 1.5, 2)]
            body += [float(len(history) >= i and all(a["jump"] for _, a in history[-i:]))
                     for i in (1, 2, 3, 4, 6, 8)]
        if self.padded:
            body += [0.]*28
        patch = self.grid[:, iy:iy+7, ix:ix+7]
        if patch.shape != (6, 7, 7):
            patch = np.zeros((6, 7, 7), "f")
        return np.concatenate((np.asarray(body, "f"), patch.ravel()))


class Actor(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(size, 128), nn.ReLU(), nn.Linear(128, 96), nn.ReLU())
        self.actor = nn.Linear(96, len(KEYS))
        self.value = nn.Linear(96, 1)
        nn.init.zeros_(self.value.weight)
        nn.init.zeros_(self.value.bias)

    def forward(self, x):
        h = self.net(x)
        return self.actor(h), self.value(h).squeeze(-1)


def load(name):
    cp = torch.load(ROOT/"models"/(name+".pt"), map_location="cpu", weights_only=True)
    if cp["schema"] != SCHEMA or cp["skills"] != SKILLS or cp["actions"] != KEYS:
        raise ValueError("Incompatible checkpoint")
    net = Actor(cp["size"])
    net.load_state_dict(cp["model"])
    return net, cp


def checkpoint(name, net, opt, meta):
    dest = ROOT/"models"
    dest.mkdir(exist_ok=True)
    torch.save(dict(meta, model=net.state_dict(), optimizer=opt.state_dict(),
                    rng=torch.get_rng_state()), dest/(name+".tmp"))
    (dest/(name+".tmp")).replace(dest/(name+".pt"))
    (dest/(name+".json")).write_text(json.dumps(meta, indent=2))


def dataset(folder, arm, relabel=False, only=None):
    xs, ys, frames = [], [], 0
    for d in trials(folder):
        case = d["case"]
        if (only and case["skill"] != only) or (not relabel and not d["success"]):
            continue
        encode = Encode(case, arm)
        history = []
        for step in d["steps"]:
            if step["decision"] >= 0:
                xs.append(encode(state, history))
                action = skills.teacher(case, state, history) if relabel else step["action"]
                ys.append(KEYS.index(normalize_action(action)))
                history.append((state, step["action"]))
                frames += len(step["frames"])
            state = step["frames"][-1]
    if not xs:
        raise ValueError("No examples")
    return torch.from_numpy(np.stack(xs)), torch.tensor(ys), frames


def fit(name, arm, seed, demo, *, aggregate=None, only=None, epochs=32, resume=None):
    start = perf_counter()
    torch.manual_seed(seed)
    x, y, frames = dataset(demo, arm, only=only)
    if aggregate:
        xx, yy, ff = dataset(aggregate, arm, True, only)
        x, y, frames = torch.cat([x, xx]), torch.cat([y, yy]), frames+ff
    net = Actor(x.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    meta = dict(schema=SCHEMA, skills=SKILLS, actions=KEYS, seed=seed, arm=arm, only=only,
                size=x.shape[1], demo=demo, aggregate=aggregate, decisions=len(y), frames=frames,
                commit=revision(), name=name, curve=[], batch=128, lr=.003, seconds=0.)
    if resume:
        _, old = load(resume)
        for key in ("demo", "aggregate", "arm", "seed", "only", "decisions"):
            if old[key] != meta[key]:
                raise ValueError("Resume mismatch: "+key)
        net.load_state_dict(old["model"])
        opt.load_state_dict(old["optimizer"])
        torch.set_rng_state(old["rng"])
        meta.update(curve=old["curve"], seconds=old["seconds"])
    elapsed = meta["seconds"]
    for epoch in range(len(meta["curve"]), epochs):
        for idx in torch.randperm(len(y)).split(128):
            loss = F.cross_entropy(net(x[idx])[0], y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            logits = net(x)[0]
            meta["curve"].append([epoch+1, F.cross_entropy(logits, y).item(),
                                  (logits.argmax(1) == y).float().mean().item()])
        meta["seconds"] = elapsed+perf_counter()-start
        if (epoch+1) % 8 == 0 or epoch+1 == epochs:
            checkpoint(name, net, opt, meta)
    print(name, len(y), meta["curve"][-1], meta["seconds"])


def controller(net, arm, case, selector=None):
    encode = Encode(case, arm)

    @torch.no_grad()
    def act(c, s, history):
        skill = selector(c, s, history) if selector else None
        features = torch.from_numpy(encode(s, history, skill))
        return KEYS[int(net(features)[0].argmax())]
    return act


def evaluate(name, split, only=None, suffix=""):
    net, cp = load(name)
    cases = skills.cases(ROOMS, split)
    if only:
        cases = [c for c in cases if c["skill"] in only]
    batch(name+"-"+split+suffix, cases, skills, lambda c: controller(net, cp["arm"], c))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--arm", choices=ARMS, default="local")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--demo", default="expert-train")
    p.add_argument("--aggregate")
    p.add_argument("--epochs", type=int, default=32)
    p.add_argument("--resume")
    p.add_argument("--specialist")
    p.add_argument("--eval", nargs="+")
    p.add_argument("--only", nargs="+")
    p.add_argument("--suffix", default="")
    p.add_argument("--skip-fit", action="store_true")
    a = p.parse_args()
    if not a.skip_fit:
        fit(a.name, a.arm, a.seed, a.demo, aggregate=a.aggregate, only=a.specialist,
            epochs=a.epochs, resume=a.resume)
    for split in a.eval or []:
        evaluate(a.name, split, a.only, a.suffix)

