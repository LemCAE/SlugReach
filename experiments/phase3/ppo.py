"""BC-start PPO on live K2 trials. Exactly 512 decisions per rollout."""

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

import torch
from torch.distributions import Categorical
from torch.nn import functional as F

from experiments.phase2.rl import ALPHA, GAMMA, phi

from .core import (
    ENDPOINT,
    ROOT,
    RainWorldEnvironment,
    batch,
    digest,
    learn,
    native,
    run,
    save,
    skills,
    trials,
)

COURSE = ("gap", "pounce", "transfer", "wall")
TEMP = 1.6


def returns(rewards, values, bootstrap, discounts):
    adv = []
    residual = 0.0
    for r, v, g in reversed(list(zip(rewards, values, discounts, strict=True))):
        residual = r + g * bootstrap - v + g * 0.95 * residual
        adv.append(residual)
        bootstrap = v
    return list(reversed(adv))


@torch.no_grad()
def collect(env, c, net, version, quota, path):
    enc = learn.Encode(c, "timed")
    field = learn.potential(c["room"], tuple(c["goal"]), 9) if version == 9 else None
    states, xs, actions, values, probs = [], [], [], [], []

    def step(c, s, h):
        x = torch.from_numpy(enc(s, h))
        logits, v = net(x)
        dist = Categorical(logits=logits / TEMP)
        a = dist.sample()
        xs.append(x)
        actions.append(a)
        values.append(v.item())
        probs.append(dist.log_prob(a))
        states.append(s)
        return learn.KEYS[a.item()]

    d = run(env, c, skills, step, budget=quota)
    terminal = d["end"] != "timeout"
    if not terminal and quota < c["limit"]:
        d["end"] = "cut"
    steps = [t for t in d["steps"] if t["decision"] >= 0]
    if not steps or d["end"] not in ("success", "timeout", "cut", "dead", "death"):
        raise RuntimeError(d["end"])
    history = []
    rewards, discounts = [], []
    for i, t in enumerate(steps):
        after = t["frames"][-1]
        if t["action"] != learn.KEYS[actions[i].item()]:
            raise RuntimeError("Action mismatch")
        history.append((states[i], t["action"]))
        last = i == len(steps) - 1
        raw = float(last and d["success"])
        g = 0 if terminal and last else GAMMA ** (len(t["frames"]) / 2)
        shaping = ALPHA * (g * phi(field, after) - phi(field, states[i]))
        t.update(raw=raw, shaping=shaping, logp=probs[i].item(), value=values[i], discount=g)
        rewards.append(raw + shaping)
        discounts.append(g)
    bootstrap = 0 if terminal else net(torch.from_numpy(enc(after, history)))[1].item()
    adv = returns(rewards, values, bootstrap, discounts)
    d.update(bootstrap=bootstrap, version=version)
    save(path, d)
    row = dict(
        room=c["room"],
        end=d["end"],
        skill=c["skill"],
        n=len(steps),
        frames=sum(len(t["frames"]) for t in steps),
        raw=sum(t["raw"] for t in steps),
        shaping=sum(t["shaping"] for t in steps),
    )
    return list(zip(xs, actions, values, probs, adv)), row


def update(net, opt, rows):
    xs, actions, v, p, a = zip(*rows)
    x, y, old = torch.stack(xs), torch.stack(actions), torch.stack(p)
    advantage = torch.tensor(a)
    target = advantage + torch.tensor(v)
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    with torch.no_grad():
        before = Categorical(logits=net(x)[0] / TEMP)
        error = (before.log_prob(y) - old).abs().max().item()
        if error > 1e-4:
            raise RuntimeError(error)
        start = torch.nn.utils.parameters_to_vector(net.parameters())
    norms = []
    for _ in range(3):
        for ids in torch.randperm(len(x)).split(128):
            logits, value = net(x[ids])
            dist = Categorical(logits=logits / TEMP)
            ratio = (dist.log_prob(y[ids]) - old[ids]).exp()
            pg = -torch.minimum(ratio * advantage[ids], ratio.clamp(0.8, 1.2) * advantage[ids]).mean()
            loss = pg + 0.5 * F.mse_loss(value, target[ids]) - 0.003 * dist.entropy().mean()
            opt.zero_grad()
            loss.backward()
            norms.append(
                float(torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True))
            )
            opt.step()
    with torch.no_grad():
        logits, value = net(x)
        after = Categorical(logits=logits / TEMP)
        return dict(
            kl=float(torch.distributions.kl_divergence(before, after).mean()),
            entropy=float(before.entropy().mean()),
            grad=max(norms),
            logp_error=error,
            changed=int((before.mode != after.mode).sum()),
            updates=len(norms),
            delta=float((torch.nn.utils.parameters_to_vector(net.parameters()) - start).norm()),
            critic=float(F.mse_loss(value, target)),
            adv_std=float(torch.tensor(a).std()),
        )


def recover_round(dest, curve):
    """Keep unpublished rollouts separately; the atomic checkpoint commits a round."""
    expected = {
        f"{r:04}-{j:03}.json.gz"
        for r, row in enumerate(curve)
        for j in range(len(row["episodes"]))
    }
    actual = {path.name for path in dest.glob("*.json.gz")}
    if expected - actual:
        raise ValueError(f"Missing committed rollouts in {dest}")
    partial = sorted(actual - expected) + [
        path.name for path in dest.iterdir()
        if path.suffix in (".tmp", ".part")
    ]
    if partial:
        archive = Path(mkdtemp(prefix="interrupted-", dir=dest))
        for name in partial:
            (dest / name).replace(archive / name)


def write_curve(dest, meta):
    temp = dest / "curve.part"
    temp.write_text(json.dumps(meta))
    temp.replace(dest / "curve.json")


def train(version, rounds, seed=11, simple=False, *, output_root=ROOT, endpoint=ENDPOINT,
          preserve_partial=False):
    name = ("probe" if simple else "ppo") + str(version) + "s" + str(seed)
    dest = output_root / name
    dest.mkdir(exist_ok=True)
    net, base = learn.load("timed11")
    torch.manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=0.0002)
    course = ("gap",) if simple else COURSE
    tasks = {
        k: [d["case"] for d in trials("train") if d["case"]["skill"] == k and d["success"]]
        for k in course
    }
    valid = [d["case"] for d in trials("valid") if d["case"]["skill"] in course]
    cfg = dict(
        version=version,
        seed=seed,
        base=base["name"],
        course=course,
        tasks=digest(tasks),
        temp=TEMP,
        gamma=GAMMA,
        alpha=ALPHA,
        lr=0.0002,
        quota=512,
        epochs=3,
        batch=128,
    )
    path = dest / "latest.pt"
    curve = []
    if path.exists():
        cp = torch.load(path, weights_only=True)
        if cp["config"] != cfg:
            raise ValueError(name)
        net.load_state_dict(cp["model"])
        opt.load_state_dict(cp["optimizer"])
        torch.set_rng_state(cp["rng"])
        curve = cp["curve"]
    if preserve_partial:
        recover_round(dest, curve)
        if path.exists():
            write_curve(dest, {key: cp[key] for key in ("config", "curve", "commit")})

    def assess(r):
        batch(name + "-v" + str(r), valid, lambda c: learn.controller(net, "timed", c),
              root=output_root, endpoint=endpoint)

    assess(len(curve))
    for r in range(len(curve), rounds):
        start = perf_counter()
        rows, episodes = [], []
        with RainWorldEnvironment(endpoint) as env:
            env.set_mode("training")
            for skill in course:
                remaining = 512 // len(course)
                count = 0
                while remaining:
                    pool = tasks[skill]
                    c = pool[(seed + r + count * 7) % len(pool)]
                    result, row = collect(
                        env, c, net, version, remaining, dest / f"{r:04}-{len(episodes):03}.json.gz"
                    )
                    rows.extend(result)
                    episodes.append(row)
                    remaining -= len(result)
                    count += 1
        metrics = update(net, opt, rows)
        curve.append(
            dict(
                **metrics,
                episodes=episodes,
                seconds=perf_counter() - start,
                decisions=len(rows),
                frames=sum(e["frames"] for e in episodes),
            )
        )
        meta = dict(config=cfg, curve=curve, commit=native.revision())
        torch.save(
            dict(meta, model=net.state_dict(), optimizer=opt.state_dict(), rng=torch.get_rng_state()),
            dest / "latest.tmp",
        )
        (dest / "latest.tmp").replace(path)
        write_curve(dest, meta)
        print(
            name, r + 1, sum(e["raw"] for e in episodes), metrics["kl"], metrics["changed"], flush=True
        )
        if (r + 1) % 20 == 0 or r + 1 == rounds:
            assess(r + 1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rounds", type=int, default=196)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--simple", action="store_true")
    p.add_argument(
        "--arms",
        nargs="+",
        type=int,
        choices=[0, 9],
        default=[0, 9],
        help="0 disables shaping, 9 uses D9",
    )
    args = p.parse_args()
    for version in args.arms:
        train(version, args.rounds, args.seed, args.simple)
