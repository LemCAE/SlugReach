"""Read local research indices without loading Torch or opening trajectory bodies."""

import fnmatch
from collections import Counter
from pathlib import Path

from experiments.records import file_sha256, jsonl, read_json

ARCHIVES = {
    "phase1": Path("datasets/examples"),
    "e00": Path("outputs/e00/e00-first"),
    "e00b": Path("outputs/e00b/diagnostic"),
    "phase2": Path("outputs/phase2"),
    "phase3": Path("outputs/phase3"),
}


def safe_name(name):
    if not name or not name.isascii() or not name[0].isalnum() or any(
        not (c.isalnum() or c in "_-") for c in name
    ):
        raise ValueError(f"Use a plain name (letters, digits, underscores, hyphens): {name!r}")
    if name.upper() in {"CON", "PRN", "AUX", "NUL", *(f"{p}{i}" for p in ("COM", "LPT") for i in range(1, 10))}:
        raise ValueError(f"Reserved Windows name: {name}")
    return name


def snapshot(paths, *, root=Path(".")):
    return {
        path.relative_to(root).as_posix(): dict(bytes=path.stat().st_size, sha256=file_sha256(path))
        for path in sorted(set(paths))
    }


def verify_files(root, records):
    missing, changed = [], []
    for name, expected in records.items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Path outside {root}: {name}")
        if not path.is_file():
            missing.append(name)
        elif path.stat().st_size != expected["bytes"] or file_sha256(path) != expected["sha256"]:
            changed.append(name)
    return dict(state="invalid" if changed else "incomplete" if missing else "complete",
                checked=len(records), missing=missing, changed=changed)


def catalogue(phase):
    path = ARCHIVES[phase] / "catalogue.json"
    return read_json(path) if path.is_file() else {}


def history_verify(phase, target=None):
    root = ARCHIVES[phase]
    manifest = catalogue(phase)
    records = manifest.get("assets", {})
    if target:
        records = {key: info for key, info in records.items()
                   if key == target or key.startswith(target.rstrip("/") + "/")}
    if not records:
        return dict(state="unverified", reason="No catalogue hashes for this scope", path=root.as_posix())
    result = verify_files(root, records)
    result.update(path=root.as_posix(), scope=target or "all", recorded_commit=manifest["git"])
    return result


def inventory(phase, kind, pattern):
    root = ARCHIVES[phase]
    if not root.is_dir():
        raise ValueError(f"Missing local archive: {root}")
    if kind == "experiment":
        if phase in ("phase2", "phase3"):
            candidates = (p for p in root.iterdir() if p.is_dir() and (
                any((p / f).is_file() for f in ("index.jsonl", "routes.json", "result.json", "curve.json", "replay.json"))
                or next(p.glob("*.json.gz"), None)
            ))
        else:
            candidates = iter((root,))
    elif kind == "model":
        candidates = (p for pattern in ("*.pt", "models/*.pt", "*/latest.pt", "checkpoints/*.zip")
                      for p in root.glob(pattern))
    elif kind == "dataset":
        candidates = iter({
            "phase1": [root / "trials", root / "terrain"],
            "e00": list(root.glob("*.jsonl.gz")) + [root / "terrain.npz"],
            "e00b": list(root.glob("*.jsonl")) + list(root.glob("*.jsonl.gz")),
            "phase2": [root / n for n in ("expert-train", "expert-test", "chain-expert", "c6", "c6valid")],
            "phase3": [root / n for n in ("train", "valid", "test", "recovery", "rooms.json", "reachability.jsonl")],
        }[phase])
    else:
        candidates = (p for p in root.iterdir() if p.suffix in (".html", ".csv", ".png") or
                      p.name in ("manifest.json", "catalogue.json", "audit.json", "summary.json", "reachability.jsonl"))
    for path in sorted(p for p in candidates if p.exists() and (
        fnmatch.fnmatch(p.name, pattern) or fnmatch.fnmatch(p.relative_to(root).as_posix(), pattern)
    )):
        name = path.parent.name + "/latest.pt" if path.name == "latest.pt" else path.name
        row = dict(name=name, path=path.as_posix())
        sidecar = path.with_suffix(".json")
        if kind == "model" and sidecar.is_file():
            meta = read_json(sidecar)
            row["config"] = sidecar.as_posix()
            if "curve" in meta:
                row["updates"] = len(meta["curve"])
        yield row


def metrics(folder, skill=None):
    index = folder / "index.jsonl"
    if index.is_file():
        rows = [r for r in jsonl(index) if skill is None or r["case"]["skill"] == skill]
        return dict(path=index.as_posix(), trials=len(rows), hits=sum(r["success"] for r in rows),
                    decisions=sum(r["decisions"] for r in rows), frames=sum(r["frames"] for r in rows),
                    end=dict(Counter(r["end"] for r in rows)), reused=sum("reused" in r for r in rows))
    for name in ("routes.json", "result.json"):
        path = folder / name
        if path.is_file() and skill is None:
            rows = read_json(path)
            return dict(path=path.as_posix(), rows=len(rows), decisions=sum(r["decisions"] for r in rows),
                        status=dict(Counter(r["status"] for r in rows)))
    curve = folder / "curve.json"
    if curve.is_file() and skill is None:
        rows = read_json(curve)["curve"]
        return dict(path=curve.as_posix(), rounds=len(rows), decisions=sum(r["decisions"] for r in rows))
    raise ValueError(f"No applicable index, route receipt or curve in {folder}")
