"""Post-screen evaluation of the frozen mixed-media executor on all 80 new arenas."""

import json

from . import compose, exploration, models, rooms
from .core import ENDPOINT, ROOT, RainWorldEnvironment


def benchmark(split):
    name = split + "-compose"
    dest = ROOT / ("rooms-" + name)
    dest.mkdir(exist_ok=True)
    net, cfg = models.load("timed")
    diver = compose.load_diver()
    results = []
    tasks = [c for c in rooms.freeze() if c["split"] == split]
    with RainWorldEnvironment(ENDPOINT) as env:
        env.set_mode("training")
        for i, c in enumerate(tasks):
            attempt, append = exploration.recorder(env, c, i, dest, results)
            item = attempt(
                "compose", lambda: compose.Compose(c["room"], c["goal"], net, cfg, diver, c["soft"])
            )
            append("compose", [item])
            print(split, i, c["source"], item["status"], flush=True)
    tmp = dest / "routes.tmp"
    tmp.write_text(json.dumps(results, indent=2))
    tmp.replace(dest / "routes.json")
    exploration.replay(name)


if __name__ == "__main__":
    for split in ("valid", "test"):
        benchmark(split)
