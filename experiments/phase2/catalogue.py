"""Local research manifest. Excludes live endpoint, private binaries and game data."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

from .native import ROOT, revision, read

MOD = Path("outputs/game/RainWorld_Data/StreamingAssets/mods/slugreach/plugins/SlugReach.dll")
PACKAGES = ("numpy", "scipy", "torch", "gymnasium", "matplotlib")
SOURCE_DIRS = ("experiments/phase2", "experiments/potential_field", "simulator/bridge", "environments/generators")
SOURCE_SUFFIXES = {".py", ".js", ".html", ".css", ".txt"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source_digests(root=Path(".")):
    code = {}
    for folder in SOURCE_DIRS:
        base = root / folder
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix in SOURCE_SUFFIXES:
                code[path.relative_to(root).as_posix()] = digest(path)
    return code


def catalogue(root=ROOT, mod=MOD, code_root=Path(".")):
    assets = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name not in ("catalogue.json", "endpoint.json") and (
                path.suffix in (".gz", ".pt", ".jsonl", ".json", ".html", ".md", ".zip", ".png")
                and not any(name in path.parts for name in ("realcheck", "probe", "c6audit"))):
            assets[path.relative_to(root).as_posix()] = dict(bytes=path.stat().st_size, sha256=digest(path))
    groups = {}
    for index in sorted(root.glob("*/index.jsonl")):
        rows = [json.loads(s) for s in index.read_text().splitlines()]
        if len(rows) != len(list(index.parent.glob("*.json.gz"))):
            raise ValueError(index)
        groups[index.parent.name] = dict(episodes=len(rows), success=sum(r["success"] for r in rows),
                                        decisions=sum(r["decisions"] for r in rows),
                                        frames=sum(r["frames"] for r in rows),
                                        seconds=sum(r["seconds"] for r in rows),
                                        commits=sorted({r["commit"] for r in rows}))
    models = {}
    for cp in sorted((root / "models").glob("*.pt")):
        cfg = json.loads(cp.with_suffix(".json").read_text())
        models[cp.stem] = dict(weights=cp.relative_to(root).as_posix(), config=f"models/{cp.stem}.json",
                               seed=cfg["seed"], observation=[cfg["schema"], cfg["arm"]],
                               decisions=cfg["decisions"], frames=cfg["frames"], fit_s=cfg["seconds"],
                               commit=cfg["commit"])
    train = {read(p)["terrain"] for p in (root / "expert-train").glob("*.json.gz")}
    test = {read(p)["terrain"] for p in (root / "c6").glob("*.json.gz")}
    valid = {read(p)["terrain"] for p in (root / "c6valid").glob("*.json.gz")}
    if len(test) != 12 or len(valid) != 1 or test & (train | valid):
        raise ValueError("C6 overlap or incomplete")
    return dict(schema="study-v1", git=revision(), python=platform.python_version(),
                packages={m: version(m) for m in PACKAGES},
                game="v1.11.8", mod_sha256=digest(mod), character="White", mode="training",
                native_training_hashes=len(train), c6_hashes=len(test),
                source_sha256=source_digests(code_root),
                groups=groups, models=models, assets=assets)


def verify(manifest_path=None, *, root=ROOT, code_root=Path("."), check_git=True):
    manifest_file = Path(manifest_path) if manifest_path else root / "catalogue.json"
    data = json.loads(manifest_file.read_text(encoding="utf-8"))
    errors = []
    if check_git and data.get("git") != revision():
        errors.append(f"git mismatch: manifest={data.get('git')} head={revision()}")
    for rel, expected in data.get("assets", {}).items():
        path = root / rel
        if not path.is_file():
            errors.append(f"missing asset: {rel}")
        elif path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
            errors.append(f"corrupt asset: {rel}")
    for name, model in data.get("models", {}).items():
        for key in ("weights", "config"):
            rel = model[key]
            if rel not in data.get("assets", {}) or not (root / rel).is_file():
                errors.append(f"missing model file {name}.{key}: {rel}")
    for rel, expected in data.get("source_sha256", {}).items():
        path = code_root / rel
        if not path.is_file():
            errors.append(f"missing source: {rel}")
        elif digest(path) != expected:
            errors.append(f"modified source: {rel}")
    if errors:
        raise ValueError("; ".join(errors[:10]))
    return dict(git=data["git"], groups=len(data["groups"]), models=len(data["models"]),
                assets=len(data["assets"]), sources=len(data["source_sha256"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true", help="Verify existing catalogue.json against local files")
    args = parser.parse_args()
    if args.verify:
        summary = verify()
        print("verified", summary["groups"], summary["models"], summary["assets"], summary["sources"])
    else:
        data = catalogue()
        (ROOT / "catalogue.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(len(data["groups"]), len(data["models"]), len(data["assets"]))
