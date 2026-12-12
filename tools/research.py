"""SlugReach research entry point. Run from the repository root."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from experiments.records import jsonl, read_json
from tools import research_assets as assets
from tools import research_runs as runs

TOPICS = Path("docs/research.md")
STATUS = Path("docs/research_state.md")


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def emit(value):
    print(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def limited(rows, limit):
    rows = list(rows)
    for row in rows[:limit]:
        emit(row)
    if len(rows) > limit:
        emit(dict(total=len(rows), shown=limit, hint="Use a pattern or increase --limit"))


def scope(phase, group):
    if group.startswith("@"):
        name, slash, suffix = group[1:].partition("/")
        path = runs.RUNS / assets.safe_name(name) / "artifacts"
        return path / assets.safe_name(suffix) if slash else path
    return assets.ARCHIVES[phase] / assets.safe_name(group)


def environment(runtime):
    result = dict(python=sys.version.split()[0], interpreter=sys.executable, packages=runs.packages())
    result["archives"] = {key: path.is_dir() for key, path in assets.ARCHIVES.items()}
    result["rooms"] = any(runs.ROOMS.glob("LAB_*.txt"))
    result["runtimes"] = {}
    for key, (folder, _) in runs.LIVE.items():
        path = Path("outputs") / folder
        result["runtimes"][key] = dict(prepared=(path / ".slugreach-runtime").is_file(),
                                       launcher_endpoint=runs.endpoint(key).is_file())
    if runtime:
        with runs.lock(runs.BASE / f"{runtime}.lock"):
            result["runtimes"][runtime]["game_version"] = runs.ping(runtime)
    return result


def knowledge(topic):
    sections = TOPICS.read_text(encoding="utf-8").split("\n## ")[1:]
    if topic:
        matches = [section for section in sections if topic.casefold() in section.splitlines()[0].casefold()]
        if not matches:
            raise ValueError("No matching topic. Run research knowledge to list topics.")
        print("\n\n".join("## " + section.strip() for section in matches))
    else:
        print(f"{TOPICS}\n" + "\n".join(section.splitlines()[0] for section in sections))


def managed_rows(kind, pattern):
    import fnmatch

    for path in sorted(runs.RUNS.glob("*/run.json")):
        receipt = read_json(path)
        name = path.parent.name
        if kind == "model" and "checkpoint" not in receipt.get("result", {}):
            continue
        if fnmatch.fnmatch(name, pattern):
            yield dict(name=name, state=receipt["state"], operation=receipt["spec"]["operation"],
                       receipt=path.as_posix(), result=receipt.get("result"), error=receipt.get("error"))


def derived(args):
    folder = runs.BASE / "views"
    suffix = ".html" if args.command == "replay" else ".png"
    output = folder / (assets.safe_name(args.name) + suffix)
    with runs.lock(output.with_suffix(suffix + ".lock")):
        if output.exists():
            raise ValueError(f"{output} already exists. Choose another name.")
        temp = output.with_name(output.stem + ".part" + suffix)
        if args.command == "replay":
            from experiments.phase3 import review

            review.build(args.name, [str(scope("phase3", g).resolve()) for g in args.groups], output=temp)
        else:
            from experiments.phase3 import plot

            {"bc": plot.bc, "ppo": plot.reinforcement}[args.figure](output=temp)
        temp.replace(output)
    emit(dict(path=output.as_posix()))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="Current research state and starting points")
    know = commands.add_parser("knowledge", help="List or open a research topic")
    know.add_argument("topic", nargs="?")
    check = commands.add_parser("check", help="Check local assets, interpreter and optionally a live bridge")
    check.add_argument("--live", choices=runs.LIVE)
    launch = commands.add_parser("launch", help="Start a private game with a separate research endpoint")
    launch.add_argument("runtime", choices=runs.LIVE)
    ls = commands.add_parser("list", help="Find historical or managed experiments, models, datasets and evidence")
    ls.add_argument("phase", choices=[*assets.ARCHIVES, "managed"])
    ls.add_argument("kind", choices=("experiment", "model", "dataset", "evidence"))
    ls.add_argument("pattern", nargs="?", default="*", help="Filename glob")
    ls.add_argument("--limit", type=positive, default=20)
    resolve = commands.add_parser("show", help="Read a managed run receipt")
    resolve.add_argument("name", type=assets.safe_name)
    resolve.add_argument("--details", action="store_true", help="Include input/output hashes and full specification")
    find = commands.add_parser("evidence", help="Look up original Phase 3 routes from reachability.jsonl")
    find.add_argument("room", help="Original or imported room name substring")
    find.add_argument("--limit", type=positive, default=10)
    find.add_argument("--details", action="store_true", help="Include all method outcomes and replay receipts")
    compare = commands.add_parser("compare", help="Read counts from indices, route receipts or training curves")
    compare.add_argument("groups", nargs="+", help="Group names or @RUN/GROUP")
    compare.add_argument("--phase", choices=("phase2", "phase3"), default="phase3")
    compare.add_argument("--skill")
    verify = commands.add_parser("verify", help="Check existing manifest hashes without regenerating them")
    verify.add_argument("phase", choices=[*assets.ARCHIVES, "managed"])
    verify.add_argument("target", nargs="?", help="Historical path/prefix relative to its archive, or managed run name")
    verify.add_argument("--current", action="store_true", help="Also check managed input identity on this machine")
    verify.add_argument("--details", action="store_true", help="Print every mismatch")
    trial = commands.add_parser("audit-trial", help="Check one Phase 3 trajectory's clock, input and success semantics")
    trial.add_argument("group", help="Phase 3 group or @RUN/GROUP")
    trial.add_argument("file", help="A .json.gz filename")
    replay = commands.add_parser("replay", help="Generate an offline player from existing Phase 3 trajectories")
    replay.add_argument("groups", nargs="+", help="Group names or @RUN/GROUP")
    replay.add_argument("--name", required=True)
    plot = commands.add_parser("plot", help="Regenerate an existing Phase 3 figure in outputs/research/views")
    plot.add_argument("figure", choices=("bc", "ppo"))
    plot.add_argument("--name", required=True)
    test = commands.add_parser("test", help="Run named unittest modules, or discover all tests")
    test.add_argument("modules", nargs="*")
    resume = commands.add_parser("resume", help="Resume or verify reuse of a managed run")
    resume.add_argument("name", type=assets.safe_name)

    for name, help_ in (
        ("infer", "Run one Phase 3 goal in a new output directory"),
        ("evaluate", "Evaluate a frozen Phase 3 model on an indexed split"),
        ("fit", "Fit or resume a Phase 3 BC checkpoint offline"),
        ("ppo", "Train or resume Phase 3 PPO at committed rollout boundaries"),
    ):
        op = commands.add_parser(name, help=help_)
        op.add_argument("name", type=assets.safe_name, help="New run name, or same name with identical parameters")
        if name != "fit":
            op.add_argument("--runtime", choices=runs.LIVE, default="main")
        if name in ("infer", "evaluate"):
            model = op.add_mutually_exclusive_group(required=name == "evaluate")
            model.add_argument("--model", type=assets.safe_name, help="Historical Phase 3 model name")
            model.add_argument("--model-from", type=assets.safe_name, help="Use a completed managed fit")
        if name == "infer":
            op.add_argument("room")
            op.add_argument("--spawn", type=int, nargs=2, required=True)
            op.add_argument("--goal", type=int, nargs=2, required=True)
            op.add_argument("--seed", type=int, default=431)
            op.add_argument("--limit", type=positive, default=100)
            op.add_argument("--skill", default="goal")
            op.add_argument("--mode", default="joint", choices=(
                "joint", "A3", "A4", "topology", "learned", "base", "rank", "diver", "compose"))
        if name == "evaluate":
            op.add_argument("split", choices=("train", "valid", "test"))
            op.add_argument("--skill", dest="filter_skills", action="append")
        if name == "fit":
            op.add_argument("--arm", default="timed", choices=(
                "local", "timed", "small", "noid", "gru", "goal", "d0", "d8", "d9", "log", "wide"))
            op.add_argument("--seed", type=int, default=11)
            op.add_argument("--n", type=positive, default=64)
            op.add_argument("--epochs", type=positive, default=24)
            op.add_argument("--k", choices=("1", "2", "mixed"), default="2")
            op.add_argument("--weighted", action="store_true")
            op.add_argument("--extra", type=assets.safe_name)
            op.add_argument("--only")
        if name == "ppo":
            op.add_argument("--rounds", type=positive, required=True)
            op.add_argument("--version", type=int, choices=(0, 9), required=True)
            op.add_argument("--seed", type=int, default=11)
            op.add_argument("--simple", action="store_true")
    return p


def verify(args):
    if args.phase == "managed":
        if not args.target:
            raise ValueError("Specify a managed run name")
        path = runs.RUNS / assets.safe_name(args.target)
        receipt = read_json(path / "run.json")
        result = runs.verify_run(path, receipt)
        if args.current:
            changes = runs.changed_identity(receipt["identity"], runs.identity(receipt["spec"]))
            result["identity"] = "changed" if changes else "match"
            result["identity_changes"] = changes
    else:
        if args.current:
            raise ValueError("Historical archives only support evidence verification here")
        result = assets.history_verify(args.phase, args.target)
    if not args.details:
        for key in ("missing", "changed", "unexpected", "identity_changes"):
            if key in result:
                result[key + "_count"] = len(result[key])
                result[key] = result[key][:5]
    emit(result)
    return 0 if result["state"] == "complete" and result.get("identity") != "changed" else 1


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    command = args.command
    try:
        if command == "status":
            print(STATUS.read_text(encoding="utf-8").strip())
        elif command == "knowledge":
            knowledge(args.topic)
        elif command == "check":
            emit(environment(args.live))
        elif command == "launch":
            return runs.launch(args.runtime)
        elif command == "list":
            if args.phase == "managed":
                if args.kind not in ("experiment", "model"):
                    raise ValueError("Use managed experiment or model, then show or verify the selected run")
                rows = managed_rows(args.kind, args.pattern)
            else:
                rows = assets.inventory(args.phase, args.kind, args.pattern)
            limited(rows, args.limit)
        elif command == "show":
            receipt = read_json(runs.RUNS / args.name / "run.json")
            if not args.details:
                receipt = {k: v for k, v in receipt.items() if k not in ("identity", "artifacts")}
            emit(receipt)
        elif command == "evidence":
            def matches():
                for row in jsonl(assets.ARCHIVES["phase3"] / "reachability.jsonl"):
                    if args.room.casefold() in (row["source"] + " " + row["case"]["room"]).casefold():
                        if args.details:
                            yield row
                        else:
                            yield {**{k: row[k] for k in ("source", "split", "task", "status", "reproduced", "exact")},
                                   **{k: row["case"][k] for k in ("room", "spawn", "goal")},
                                   "hits": {key: value["last"] for key, value in row["methods"].items()
                                            if value["status"] == "REACHABLE"}}
            limited(matches(), args.limit)
        elif command == "compare":
            for group in args.groups:
                emit(dict(group=group, **assets.metrics(scope(args.phase, group), args.skill)))
        elif command == "verify":
            return verify(args)
        elif command == "audit-trial":
            from experiments.phase3.audit import audit_trial, read

            if not args.file.endswith(".json.gz"):
                raise ValueError("Expected a .json.gz filename")
            assets.safe_name(args.file.removesuffix(".json.gz"))
            path = scope("phase3", args.group) / args.file
            data = read(path)
            emit(dict(path=path.as_posix(), controlled=audit_trial(path, data), outcome=data["status"]))
        elif command in ("replay", "plot"):
            derived(args)
        elif command == "test":
            tests = [*args.modules, "-v"] if args.modules else ["discover", "-s", "tests", "-v"]
            return subprocess.call([sys.executable, "-m", "unittest", *tests])
        elif command == "resume":
            emit(runs.run(args.name))
        else:
            options = vars(args).copy()
            options.pop("command")
            name, runtime = options.pop("name"), options.pop("runtime", None)
            if command in ("infer", "evaluate"):
                if (options["model"] or options["model_from"]) and options.get("mode") in ("rank", "diver"):
                    raise ValueError("Rank and diver use their own specialized weights")
                options["model"] = ("policy" if options["model_from"] else options["model"] or
                                    ("active" if options.get("mode") == "base" else "timed"))
            if command == "fit" and options["k"] != "mixed":
                options["k"] = int(options["k"])
            emit(runs.run(name, dict(operation=command, args=options, runtime=runtime)))
    except (OSError, ValueError, RuntimeError, KeyError, ImportError) as exc:
        print(f"research: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    raise SystemExit(main())
