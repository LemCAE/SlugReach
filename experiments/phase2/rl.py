"""On-policy actor critic. Equal decision budgets per skill, native resets only."""
import argparse
import math
from time import perf_counter

import torch
from torch.distributions import Categorical

from simulator.bridge import RainWorldEnvironment
from . import skills
from .learn import (Actor, Encode, KEYS, checkpoint, controller, load, potential, sample)
from .native import ROOT, ROOMS, ENDPOINT, batch, head, revision, run, save

COURSE = ("gap", "pipe", "combo", "wall", "transfer", "pole")
GAMMA, ALPHA = .995, .25


def shape(before, after, terminated):
    return ALPHA * (GAMMA*(0. if terminated else after) - before)


def phi(p, state):
    if p is None or state is None:
        return 0.
    x, y = head(state)
    return sample(p, math.floor(x), math.floor(y))


def collect(env, case, net, arm, version, budget, path):
    encode = Encode(case, arm)
    p = None if version is None else potential(case["room"], tuple(case["goal"]), version)
    rows = []

    def act(c, s, h):
        logits, v = net(torch.from_numpy(encode(s, h)))
        dist = Categorical(logits=logits)
        a = dist.sample()
        rows.append((dist.log_prob(a), v, dist.entropy(), s, KEYS[int(a)]))
        return KEYS[int(a)]

    d = run(env, case, skills, act, budget=budget)
    terminal = d["end"] != "timeout"
    if not terminal and budget < case["limit"]:
        d["end"] = "cut"
    state = d["steps"][-1]["frames"][-1]
    history = [(s, a) for _, _, _, s, a in rows]
    with torch.no_grad():
        tail = 0. if terminal else net(torch.from_numpy(encode(state, history)))[1].item()
    d.update(bootstrap=tail, version=version, gamma=GAMMA, alpha=ALPHA)
    steps = [step for step in d["steps"] if step["decision"] >= 0]
    losses = []
    for i in reversed(range(len(rows))):
        logp, v, entropy, before, _ = rows[i]
        step = steps[i]
        last = i == len(rows)-1
        raw = float(last and d["success"])
        bonus = shape(phi(p, before), phi(p, step["frames"][-1]), last and terminal)
        step.update(raw=raw, shaping=bonus)
        tail = raw+bonus+GAMMA*tail
        advantage = tail-v
        losses.append(-logp*advantage.detach()+.5*advantage.square()-.001*entropy)
    save(path, d)
    return losses, dict(end=d["end"], frames=d["frames"], ticks=sum(len(s["frames"]) for s in steps),
                        decisions=len(rows), raw=sum(s["raw"] for s in steps),
                        shaping=sum(s["shaping"] for s in steps), seconds=d["seconds"])


def train(name, base, version, rounds=2, quota=96, scratch=False, resume=False):
    net, old = load(base)
    seed, arm = old["seed"], old["arm"]
    torch.manual_seed(seed)
    if scratch:
        net = Actor(old["size"])
    opt = torch.optim.Adam(net.parameters(), lr=.0005)
    meta = {k: old[k] for k in ("schema", "skills", "actions", "size", "seed", "arm")}
    meta.update(base=base, name=name, scratch=scratch, gamma=GAMMA, alpha=ALPHA,
                version=version, lr=.0005, quota=quota, course=COURSE, commit=revision(),
                curve=[], decisions=0, frames=0, seconds=0.)
    if resume:
        model, previous = load(name)
        for k in ("base", "version", "quota", "course", "scratch"):
            if previous[k] != meta[k]:
                raise ValueError("Resume mismatch "+k)
        net.load_state_dict(model.state_dict())
        opt.load_state_dict(previous["optimizer"])
        torch.set_rng_state(previous["rng"])
        for k in ("curve", "decisions", "frames", "seconds"):
            meta[k] = previous[k]
    elif (ROOT/"models"/(name+".pt")).exists():
        raise FileExistsError(name)
    tasks = skills.cases(ROOMS, "train")
    valid = [c for c in skills.cases(ROOMS, "valid") if c["skill"] in COURSE]
    def assess():
        batch(name+"-v"+str(meta["decisions"]), valid, skills, lambda c: controller(net, arm, c))
    assess()
    for r in range(len(meta["curve"]), rounds):
        start = perf_counter()
        episodes, losses = [], []
        with RainWorldEnvironment(ENDPOINT) as env:
            env.set_mode("training")
            for skill in COURSE:
                case = [c for c in tasks if c["skill"] == skill][(seed+r) % 4]
                remaining = quota
                while remaining:
                    path = ROOT/name/f"r{r}-{len(episodes):03}.json.gz"
                    loss, row = collect(env, case, net, arm, version, remaining, path)
                    if not loss:
                        raise RuntimeError("No live policy step")
                    remaining -= len(loss)
                    losses.extend(loss)
                    episodes.append(dict(row, skill=skill, room=case["room"]))
        loss = torch.stack(losses).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), .5, error_if_nonfinite=True)
        opt.step()
        meta["decisions"] += len(losses)
        meta["frames"] += sum(e["ticks"] for e in episodes)
        meta["seconds"] += perf_counter()-start
        meta["curve"].append(dict(episodes=episodes, loss=loss.item(), decisions=meta["decisions"]))
        checkpoint(name, net, opt, meta)
        assess()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("base")
    p.add_argument("--version", type=int, choices=range(10))
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--quota", type=int, default=96)
    p.add_argument("--scratch", action="store_true")
    p.add_argument("--resume", action="store_true")
    train(**vars(p.parse_args()))
