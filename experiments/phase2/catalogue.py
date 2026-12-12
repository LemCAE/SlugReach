"""Local research manifest. Excludes live endpoint, private binaries and game data."""
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

from .native import ROOT, revision, read


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def catalogue():
    assets = {}
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and path.name not in ("catalogue.json", "endpoint.json") and (
                path.suffix in (".gz", ".pt", ".jsonl", ".json", ".html", ".md", ".zip", ".png")
                and not any(name in path.parts for name in ("realcheck", "probe", "c6audit"))):
            assets[path.relative_to(ROOT).as_posix()] = dict(bytes=path.stat().st_size, sha256=digest(path))
    groups = {}
    for index in sorted(ROOT.glob("*/index.jsonl")):
        rows = [json.loads(s) for s in index.read_text().splitlines()]
        if len(rows) != len(list(index.parent.glob("*.json.gz"))):
            raise ValueError(index)
        groups[index.parent.name] = dict(episodes=len(rows), success=sum(r["success"] for r in rows),
                                        decisions=sum(r["decisions"] for r in rows),
                                        frames=sum(r["frames"] for r in rows),
                                        seconds=sum(r["seconds"] for r in rows),
                                        commits=sorted({r["commit"] for r in rows}))
    models = {}
    for cp in sorted((ROOT/"models").glob("*.pt")):
        cfg = json.loads(cp.with_suffix(".json").read_text())
        models[cp.stem] = dict(weights=cp.relative_to(ROOT).as_posix(), config=f"models/{cp.stem}.json",
                               seed=cfg["seed"], observation=[cfg["schema"], cfg["arm"]],
                               decisions=cfg["decisions"], frames=cfg["frames"], fit_s=cfg["seconds"],
                               commit=cfg["commit"])
    train = {read(p)["terrain"] for p in (ROOT/"expert-train").glob("*.json.gz")}
    test = {read(p)["terrain"] for p in (ROOT/"c6").glob("*.json.gz")}
    valid = {read(p)["terrain"] for p in (ROOT/"c6valid").glob("*.json.gz")}
    if len(test) != 12 or len(valid) != 1 or test & (train | valid):
        raise ValueError("C6 overlap or incomplete")
    mod = Path("outputs/game/RainWorld_Data/StreamingAssets/mods/slugreach/plugins/SlugReach.dll")
    code = {str(p): digest(p) for folder in ("experiments/phase2", "experiments/potential_field")
            for p in Path(folder).glob("*.py")}
    return dict(schema="study-v1", git=revision(), python=platform.python_version(),
                packages={m: version(m) for m in ("numpy", "scipy", "torch", "gymnasium")},
                game="v1.11.8", mod_sha256=digest(mod), character="White", mode="training",
                native_training_hashes=len(train), c6_hashes=len(test), source_sha256=code,
                groups=groups, models=models, assets=assets)


if __name__ == "__main__":
    data = catalogue()
    (ROOT/"catalogue.json").write_text(json.dumps(data, indent=2))
    print(len(data["groups"]), len(data["models"]), len(data["assets"]))
