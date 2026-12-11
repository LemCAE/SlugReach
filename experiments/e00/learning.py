"""E00 BC and Stable-Baselines3 PPO on the same actor and observations."""
from collections import Counter, deque
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from .environment import ACTIONS, Environment, GAMMA, NEUTRAL, OBS_VERSION, center, observation
from .tasks import COURSES
from .teacher import attempt, dump, episode, put, read_traces

ROLLOUT = 2048
MIX = (0.30, 0.40, 0.30)
TRAIN_BATCH = 128
PROCESS = psutil.Process()
PROCESS.cpu_percent()


class Encoder(BaseFeaturesExtractor):
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=128)
        channels, height, width = observation_space["terrain"].shape
        self.terrain = nn.Sequential(
            nn.Conv2d(channels, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten(),
            nn.Linear(32*((height+3)//4)*((width+3)//4), 128), nn.ReLU(),
        )
        self.body = nn.Sequential(nn.Linear(observation_space["body"].shape[0], 64),
                                  nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.fusion = nn.Sequential(nn.Linear(192, 128), nn.ReLU())

    def forward(self, obs):
        return self.fusion(torch.cat((self.terrain(obs["terrain"]), self.body(obs["body"])), dim=1))


class LoggedPPO(PPO):
    update_hook = None

    def train(self):
        start = time.perf_counter()
        super().train()
        if self.update_hook:
            self.update_hook(time.perf_counter() - start, self.logger.name_to_value)

    def _excluded_save_params(self):
        return super()._excluded_save_params() + ["update_hook"]


def load_data(run, split, live):
    archive = run / f"{split}.jsonl.gz"
    obs, labels = [], []
    counts = {course: Counter() for course in COURSES}
    with np.load(run / "terrain.npz") as grids:
        grid_cache = {name: grids[name] for name in grids.files}
    hashes = read_json(run / "terrain_hashes.json")
    for n, trace in enumerate(read_traces(archive), 1):
        task = trace["task"]
        grid = grid_cache[task["room"]]
        if hashes[task["room"]] != trace["terrain_hash"] or not trace["success"]:
            raise ValueError(f"Incorrect terrain or outcome for {task['id']}")
        states = [trace["initial"], *trace["frames"]]
        if len(states) != len(trace["actions"])*2+1:
            raise ValueError(f"Misaligned trace length in {task['id']}")
        prior = NEUTRAL
        for i, action in enumerate(trace["actions"]):
            before, first, second = states[2*i:2*i+3]
            if before["tick"] != 2*i or any(
                frame["requested"][key] != value
                for frame in (first, second) for key, value in ACTIONS[action].items()
            ):
                raise ValueError(f"Misaligned decision or action in {task['id']} at {i}")
            obs.append(observation(before, grid, task["target"], prior))
            labels.append(action)
            counts[task["course"]][action] += 1
            prior = action
        if time.monotonic()-live.last > 6:
            live.emit("DATA", f"{split} loaded {n} episodes and {len(labels)} decisions")
    arrays = {key: torch.from_numpy(np.stack([row[key] for row in obs])) for key in obs[0]}
    return arrays, torch.tensor(labels), {course: dict(counts[course]) for course in COURSES}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checkpoint(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".part.zip")
    model.save(temporary)
    os.replace(temporary, path)


def logits(policy, obs):
    features = policy.extract_features(obs)
    return policy.action_net(policy.mlp_extractor.forward_actor(features))


def policy_action(model, deterministic=True):
    def choose(obs, _state, _i):
        return model.predict(obs, deterministic=deterministic)[0].item()
    return choose


def evaluate(env, tasks, name, choose, live, *, test=False, step=0, seed=0):
    live.phase("TEST" if test else "VALIDATION", f"{name}; n={len(tasks)}; fixed cases; seed={seed}")
    start = time.monotonic()
    counts = Counter()
    output = live.directory / ("test" if test else "validation")
    output.mkdir(exist_ok=True)
    kept = set()
    with (output / f"{name}.jsonl").open("w", encoding="utf-8", buffering=1) as report:
        for i, task in enumerate(tasks, 1):
            course = task["course"]
            live.operation = f"{name} {i}/{len(tasks)} {task['id']}"
            trace = choose(task)
            counts[course, "n"] += 1
            counts[course, "successes"] += trace["success"]
            counts[course, "ticks"] += trace["ticks"]
            counts[course, "decisions"] += trace["decisions"]
            counts[course, trace["end"]] += 1
            put(report, {k: v for k, v in trace.items() if k not in ("frames", "actions", "initial")})
            key = (course, trace["end"])
            if test and key not in kept:
                dump(output / f"{name}-{course}-{trace['end']}.json", trace)
                kept.add(key)
            if time.monotonic()-live.last > 6:
                live.emit("PROGRESS", f"{name} {i}/{len(tasks)} {successes(counts)}/{i} successes")
    per_course = {course: {key: counts[course, key] for key in
                           ("n", "successes", "ticks", "decisions", "TIMEOUT")} for course in COURSES}
    per_course["all"] = {key: sum(row[key] for row in per_course.values())
                         for key in ("n", "successes", "ticks", "decisions", "TIMEOUT")}
    prefix = f"test/{name}" if test else "validation/bc" if name.startswith("bc") else "validation/ppo"
    for row in per_course.values():
        row["rate"] = row["successes"] / max(row["n"], 1)
    duration = time.monotonic()-start
    live.emit("RESULT", f"{name} {per_course}; eval {duration:.1f}s", counts=per_course,
              step=step, scalars={f"{prefix}/{course}/success_rate": row["rate"]
                                  for course, row in per_course.items()}, duration_s=duration)
    return per_course["all"]["successes"]


def successes(counts):
    return sum(counts[c, "successes"] for c in COURSES)


def validate(env, tasks, name, model, live, step, seed):
    choose = policy_action(model)
    return evaluate(env, tasks, name, lambda task: episode(env, task, choose, capture=False),
                    live, step=step, seed=seed)


def run_bc(model, env, validation, args, live):
    live.phase("E00.3 BC", f"cross-entropy; device={args.device}; seed={args.seed}; epochs={args.epochs}; batch={TRAIN_BATCH}")
    x_train, y_train, train_counts = load_data(args.run, "train", live)
    x_val, y_val, val_counts = load_data(args.run, "validation", live)
    dump(args.run / "action_counts.json", {"train": train_counts, "validation": val_counts})
    live.emit("LABELS", f"train={len(y_train)} validation={len(y_val)}; train counts={train_counts}")
    policy = model.policy
    lr = 0.001
    params = list(policy.features_extractor.parameters()) + list(policy.action_net.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)
    rng = torch.Generator().manual_seed(args.seed)
    best = (-1, -math.inf)
    output = args.run / "checkpoints"
    sample = {key: tensor[:8].to(model.device) for key, tensor in x_val.items()}
    expected = None
    for epoch in range(1, args.epochs+1):
        live.stage = "E00.3 BC"
        for label, x, y in (("train", x_train, y_train), ("val", x_val, y_val)):
            training = label == "train"
            policy.set_training_mode(training)
            idx = torch.randperm(len(y), generator=rng) if training else torch.arange(len(y))
            total_loss = total_right = samples = 0
            batches = idx.split(TRAIN_BATCH)
            for i, batch in enumerate(batches, 1):
                live.operation = f"epoch {epoch}/{args.epochs} {label} batch {i}/{len(batches)}"
                bx = {key: data[batch].to(model.device) for key, data in x.items()}
                by = y[batch].to(model.device)
                with torch.set_grad_enabled(training):
                    prediction = logits(policy, bx)
                    loss = F.cross_entropy(prediction, by)
                    if training:
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                total_loss += float(loss.detach())*len(batch)
                total_right += int((prediction.argmax(dim=1) == by).sum())
                samples += len(batch)
                if time.monotonic()-live.last > 6:
                    live.emit("BATCH", f"{live.operation}; loss={total_loss/samples:.4f}; lr={lr:g}")
            if not math.isfinite(total_loss):
                raise RuntimeError("Non-finite BC loss")
            value, acc = total_loss/samples, total_right/samples
            dump_step = {f"bc/{label}/loss": value, f"bc/{label}/accuracy": acc, "bc/lr": lr}
            live.emit("EPOCH", f"{epoch}/{args.epochs} {label} loss={value:.5f} acc={acc:.3f} lr={lr:g}",
                      step=epoch, scalars=dump_step)
        checkpoint(model, output / "bc-latest.zip")
        if epoch == 1 or epoch % 6 == 0 or epoch == args.epochs:
            score = validate(env, validation, f"bc-{epoch:02}", model, live, epoch, args.seed)
            if (score, -value) > best:
                best = (score, -value)
                with torch.no_grad():
                    expected = logits(policy, sample).clone()
                checkpoint(model, output / "bc-best.zip")
                dump(args.run / "bc_best.json", dict(epoch=epoch, successes=score, val_loss=value))
    return sample, expected


def resource_sample():
    memory = psutil.virtual_memory()
    out = dict(python_rss_mib=PROCESS.memory_info().rss / 2**20,
               python_cpu_pct=PROCESS.cpu_percent(),
               system_available_mib=memory.available / 2**20, system_used_pct=memory.percent)
    return out


def benchmark(env, model, task, args, live):
    live.phase("E00.4 PROFILE", "256 original-physics k=2 decisions; timed bridge, reset, observation and CPU policy")
    obs, _ = env.reset(options={"task": task})
    # Teacher rollout stays within the supported task surface. Profile one decision at a time.
    from .teacher import Teacher
    controller = Teacher(task, task["teacher_variant"])
    n = 256
    timings = {"bridge": [], "game": [], "infer": [], "observation": [], "reset": [env.reset_s]}
    warm = policy_action(model)
    for _ in range(12):
        warm(obs, None, 0)
    start = time.perf_counter()
    for i in range(n):
        tick = time.perf_counter()
        warm(obs, None, 0)
        timings["infer"].append(time.perf_counter()-tick)
        obs, _, terminated, truncated, info = env.step(controller(env.state))
        timings["bridge"].append(info["bridge_s"])
        timings["game"].append(info["game_ms"]/1000)
        timings["observation"].append(info["observation_s"])
        if (terminated or truncated) and i+1 != n:
            obs, _ = env.reset(options={"task": task})
            timings["reset"].append(env.reset_s)
            controller = Teacher(task, task["teacher_variant"])
    elapsed = time.perf_counter()-start
    result = dict(duration_s=elapsed, decisions=n, physics=n*2, decisions_per_s=n/elapsed,
                  timing_ms={key: dict(p50=float(np.median(data)*1000),
                                       p95=float(np.percentile(data, 95)*1000), n=len(data))
                             for key, data in timings.items()},
                  device=str(model.device), torch_threads=torch.get_num_threads(), **resource_sample())
    dump(args.run / "profile.json", result)
    live.emit("BENCHMARK", str(result), **result)


class Sampling(BaseCallback):
    def __init__(self, live, budget, previous=None):
        super().__init__()
        self.live, self.budget = live, budget
        self.previous = previous or {}
        self.physics = self.previous.get("physics", 0)
        self.counts = Counter(self.previous.get("counts", {}))
        self.recent = deque(maxlen=100)
        self.raw = self.shaping = 0.
        self.episode_raw = self.episode_shaping = 0.
        self.window = None

    def _on_rollout_start(self):
        self.num_timesteps = self.model.num_timesteps
        self.live.stage = "E00 PPO"
        self.live.operation = f"sampling starting at {self.num_timesteps}/{self.budget}"
        self.window = (time.perf_counter(), self.num_timesteps, self.physics)

    def report(self):
        start, decisions, physics = self.window
        now = time.perf_counter()
        delta = max(now-start, .0001)
        rate = (self.num_timesteps-decisions)/delta
        tps = (self.physics-physics)/delta
        metrics = {"ppo/decisions": self.num_timesteps, "ppo/physics": self.physics,
                   "ppo/sample_decisions_s": rate, "ppo/sample_tps": tps,
                   "ppo/episodes": sum(self.counts[c+"/episodes"] for c in COURSES)}
        recent = {}
        for c in (*COURSES, "all"):
            rows = [row for row in self.recent if c == "all" or row[0] == c]
            recent[c] = (sum(row[1] for row in rows), len(rows))
            if rows:
                metrics[f"ppo/{c}/success_rate"] = recent[c][0]/len(rows)
                metrics[f"ppo/{c}/timeout_rate"] = sum(row[2] == "TIMEOUT" for row in rows)/len(rows)
                metrics[f"ppo/{c}/raw_reward"] = float(np.mean([row[3] for row in rows]))
                metrics[f"ppo/{c}/shaping_reward"] = float(np.mean([row[4] for row in rows]))
        msg = (f"{self.num_timesteps}/{self.budget} ({self.num_timesteps/self.budget:.1%}); "
               f"physics={self.physics}; {rate:.1f} decisions/s, {tps:.1f} TPS; "
               f"recent success={recent}; counts={dict(self.counts)}")
        self.live.emit("SAMPLE", msg, step=self.num_timesteps, scalars=metrics, recent=recent,
                       counts=dict(self.counts))
        self.window = (now, self.num_timesteps, self.physics)

    def _on_step(self):
        info = self.locals["infos"][0]
        c = info["course"]
        self.physics += info["actual_ticks"]
        self.counts[c+"/decisions"] += 1
        self.episode_raw += info["raw_reward"]
        self.episode_shaping += info["shaping_reward"]
        self.raw += info["raw_reward"]
        self.shaping += info["shaping_reward"]
        if info["end"]:
            if info["end"] == "TIMEOUT":
                assert info["TimeLimit.truncated"] and "terminal_observation" in info
            self.counts[c+"/episodes"] += 1
            self.counts[c+"/"+info["end"]] += 1
            self.recent.append((c, info["success"], info["end"], self.episode_raw, self.episode_shaping))
            self.episode_raw = self.episode_shaping = 0.
        self.live.operation = f"sampling {c} {self.num_timesteps}/{self.budget}, episode tick={info['tick']}"
        if time.perf_counter()-self.window[0] >= 6 or self.num_timesteps-self.window[1] >= 1000:
            self.report()
        return True

    def _on_rollout_end(self):
        self.report()
        self.live.operation = f"gradient update at {self.num_timesteps} decisions"

    def state(self):
        return dict(physics=self.physics, counts=dict(self.counts),
                    raw_reward=self.raw, shaping_reward=self.shaping)


def run_ppo(model, env, train_tasks, validation, args, live):
    by_course = {c: [task for task in train_tasks if task["course"] == c] for c in COURSES}
    def select(rng):
        course = rng.choice(COURSES, p=MIX)
        cases = by_course[course]
        return cases[rng.integers(len(cases))]

    training = Environment(env.bridge, select, shaping=not args.sparse)
    training.np_random = np.random.default_rng(args.seed+71)
    model.set_env(training)
    model.set_logger(configure(str(args.run), []))
    initial_step = model.num_timesteps
    budget = math.ceil(args.decisions/ROLLOUT)*ROLLOUT
    if initial_step >= budget:
        raise ValueError("Checkpoint already reached the requested PPO budget.")
    checkpoint_dir = args.run / "checkpoints"
    initial = read_json(args.resume.with_suffix(".json")) if args.resume else None
    if initial and initial["decisions"] != initial_step:
        raise ValueError("Checkpoint and metrics sidecar disagree.")
    if initial:
        training.np_random = np.random.default_rng(np.random.SeedSequence([args.seed, initial_step]))
    monitor = Sampling(live, budget, initial)
    if initial:
        monitor.raw, monitor.shaping = initial["raw_reward"], initial["shaping_reward"]
    milestones = sorted({x for x in (6144, 18432, 34816, budget) if initial_step < x <= budget})
    best_path = args.run / "ppo_best.json"
    top_score = read_json(best_path)["successes"] if best_path.exists() else -1

    def save(name, extra=None):
        path = checkpoint_dir / (name + ".zip")
        checkpoint(model, path)
        dump(path.with_suffix(".json"), monitor.state() | dict(decisions=model.num_timesteps,
             observation=OBS_VERSION, seed=args.seed, shaping=not args.sparse,
             training_config=str(args.run / "training.json")) | (extra or {}))

    def updated(duration, logged):
        metrics = {key.replace("train/", "ppo/update/"): float(value)
                   for key, value in logged.items() if key.startswith("train/")
                   and isinstance(value, (int, float, np.floating)) and math.isfinite(value)}
        for name in ("approx_kl", "entropy_loss", "clip_fraction", "value_loss"):
            if f"ppo/update/{name}" not in metrics:
                raise RuntimeError(f"Missing or non-finite PPO metric {name}")
        if not all(torch.isfinite(p).all() for p in model.policy.parameters()):
            raise RuntimeError("Non-finite model params during PPO update")
        metrics["ppo/update/transitions_s"] = ROLLOUT*model.n_epochs/duration
        live.emit("UPDATE", f"decisions={model.num_timesteps}; update={duration:.2f}s; {metrics}",
                  step=model.num_timesteps, scalars=metrics, duration_s=duration, resources=resource_sample())
        save("ppo-latest")

    model.update_hook = updated
    for boundary in milestones:
        live.phase("E00.4 PPO SMOKE" if boundary <= 6144 else "E00.5 PPO",
                   f"device={args.device}; seed={args.seed}; mix={dict(zip(COURSES,MIX))}; "
                   f"collect {model.num_timesteps}->{boundary}/{budget}; checkpoints={checkpoint_dir}")
        model.learn(boundary-model.num_timesteps, callback=monitor, reset_num_timesteps=False)
        name = f"ppo-{boundary:05}"
        save(name)
        if boundary == 6144:
            loaded = LoggedPPO.load(checkpoint_dir / (name+".zip"), device=args.device)
            if loaded.num_timesteps != boundary or not loaded.policy.optimizer.state:
                raise RuntimeError("PPO reload lost its update count or optimizer state.")
            for key, value in model.policy.state_dict().items():
                torch.testing.assert_close(loaded.policy.state_dict()[key], value, atol=0, rtol=0)
            live.emit("CHECKPOINT", f"{name} reloaded with identical policy parameters and optimizer state present")
        score = validate(env, validation, name, model, live, boundary, args.seed)
        if score > top_score:
            top_score = score
            save("ppo-best", {"validation_successes": score})
            dump(best_path, {"decisions": boundary, "successes": score})
        # Evaluation resets the shared game. The prior rollout bootstrapped its own
        # last observation before evaluation. Start a fresh episode for the next rollout.
        if boundary != budget:
            live.emit("SAMPLING_RESET", f"evaluation boundary; discarded partial episode at tick "
                      f"{training.state['tick']}; counted its transitions")
            monitor.episode_raw = monitor.episode_shaping = 0.
            model.set_env(model.get_env(), force_reset=True)
    save("ppo-final")
    dump(args.run / "ppo_summary.json", monitor.state() | dict(decisions=model.num_timesteps))


def replay(env, args, live):
    record = read_json(args.trace) if args.trace else None
    if record:
        task = record["task"]
        choose = lambda _obs, _state, index: record["actions"][index]
    else:
        tasks = read_json(args.run / "test_tasks.json") + read_json(args.run / "validation_tasks.json")
        task = next((task for task in tasks if task["id"] == args.task), None)
        if task is None:
            raise ValueError("Unknown fixed validation or test task ID.")
        model = LoggedPPO.load(args.checkpoint, device=args.device)
        model.set_random_seed(args.seed)
        choose = policy_action(model, deterministic=not args.stochastic)

    def show(action, info, state):
        x, y = center(state)
        live.emit("FRAME", f"tick={info['tick']} clock={info['game_clock']} "
                  f"center=({x:.2f},{y:.2f}) action={action} {ACTIONS[action]} applied={state['input']}")

    live.phase("REPLAY", f"debug 40 Hz; task={task['id']} goal={task['target']}; "
               f"source={args.trace or args.checkpoint}; stochastic={args.stochastic}")
    start = time.monotonic()
    result = episode(env, task, choose, show=show)
    errors = None
    if record:
        if (result["ticks"] != record["ticks"] or result["end"] != record["end"]
                or result["terrain_hash"] != record["terrain_hash"]):
            raise RuntimeError("Recorded action replay diverged in outcome, timing, or geometry.")
        errors = {
            key: max(abs(a[key][axis]-b[key][axis])
                     for left, right in zip([record["initial"], *record["frames"]],
                                            [result["initial"], *result["frames"]], strict=True)
                     for a, b in zip(left["chunks"], right["chunks"], strict=True)
                     for axis in ("x", "y"))
            for key in ("position", "velocity")
        }
    directory = args.run / "replays"
    directory.mkdir(exist_ok=True)
    filename = Path(args.trace or args.checkpoint).stem + "-" + task["id"] + ".json"
    duration = time.monotonic()-start
    dump(directory / filename, result | dict(source=str(args.trace or args.checkpoint),
                                             wall_s=duration, max_chunk_error=errors))
    live.emit("RESULT", f"{result['end']} at {result['ticks']} ticks; {duration:.2f}s; "
              f"max replay error={errors}; {directory / filename}")


def run_stage(env, args, live):
    torch.set_num_threads(args.threads)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Install a CUDA-enabled PyTorch build before using --device cuda.")
    if args.stage == "replay":
        replay(env, args, live)
        return
    config = read_json(args.run / "config.json")
    if config["observation"] != OBS_VERSION or config["seed"] != args.seed:
        raise ValueError("Run seed or observation version does not match the dataset.")
    ckpt = args.run / "checkpoints"
    if args.stage == "evaluate":
        tasks = read_json(args.run / "test_tasks.json")
        rng = np.random.default_rng(args.seed+95)
        if args.checkpoint is None:
            for name, choose in (
                ("random", lambda task: episode(env, task, lambda *_: rng.integers(len(ACTIONS)))),
                ("teacher", lambda task: attempt(env, task, task["teacher_variant"])),
            ):
                evaluate(env, tasks, name, choose, live, test=True, seed=args.seed)
        paths = [args.checkpoint] if args.checkpoint else [ckpt / f"{name}.zip" for name in ("bc-best", "ppo-final")]
        for path in paths:
            choose = policy_action(LoggedPPO.load(path, device=args.device))
            evaluate(env, tasks, path.stem, lambda task: episode(env, task, choose),
                     live, test=True, seed=args.seed)
        return

    validation = read_json(args.run / "validation_tasks.json")
    train = read_json(args.run / "train_tasks.json")
    if args.resume:
        meta = read_json(args.resume.with_suffix(".json"))
        if meta["observation"] != OBS_VERSION or meta["seed"] != args.seed or meta["shaping"] == args.sparse:
            raise ValueError("Resume configuration differs from the saved run.")
    elif (ckpt / "ppo-latest.zip").exists():
        raise ValueError("PPO weights already exist. Use --resume or create a fresh run.")
    options = dict(gamma=GAMMA, gae_lambda=.95, learning_rate=3e-4, n_steps=ROLLOUT,
                   batch_size=TRAIN_BATCH, n_epochs=5, clip_range=.2, ent_coef=.01,
                   vf_coef=.5, max_grad_norm=.5)
    live.phase("TRAIN", f"seed={args.seed}; BC epochs={args.epochs}; PPO target={args.decisions}; "
               f"device={args.device}; threads={args.threads}; PPO {options}")
    if not args.resume:
        options_record = dict(seed=args.seed, target_decisions=args.decisions, epochs=args.epochs,
                              device=args.device, cpu_threads=args.threads, shaping=not args.sparse,
                              mix=dict(zip(COURSES, MIX)), observation=OBS_VERSION, torch=torch.__version__,
                              revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                              **options)
        dump(args.run / "training.json", options_record)
        model = LoggedPPO("MultiInputPolicy", env, device=args.device, seed=args.seed,
                          policy_kwargs=dict(features_extractor_class=Encoder, net_arch=[]), **options)
        live.emit("MODEL", f"parameters={sum(x.numel() for x in model.policy.parameters()):,}")
        benchmark(env, model, train[0], args, live)
        sample, expected = run_bc(model, env, validation, args, live)
        model = LoggedPPO.load(ckpt / "bc-best.zip", device=args.device)
        with torch.no_grad():
            torch.testing.assert_close(logits(model.policy, sample), expected, atol=0, rtol=0)
        if model.policy.optimizer.state:
            raise RuntimeError("PPO optimizer should start with empty state after BC.")
        live.emit("TRANSFER", "BC -> PPO: all 144 actor logits identical; PPO optimizer starts fresh.")
    else:
        model = LoggedPPO.load(args.resume, device=args.device)
        live.emit("RESUME", f"restored optimizer and timestep={model.num_timesteps}; fresh game and RNG stream")
    run_ppo(model, env, train, validation, args, live)
