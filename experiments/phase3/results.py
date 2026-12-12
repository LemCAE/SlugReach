"""Recompute paired results and small publication tables from local native trial indices."""

import csv
import json
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .core import ROOT, trials
from .models import TIMING
from .study import FIELD


def rows(name):
    return [json.loads(s) for s in (ROOT / name / "index.jsonl").read_text().splitlines()]


def hits(ds):
    return sum(d["success"] for d in ds)


def subset(name, keys=None):
    return [d for d in rows(name) if keys is None or d["case"]["skill"] in keys]


def rate(ds):
    return f"{hits(ds)}/{len(ds)}"


def table(header, data):
    def row(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([row(header), row(["---"] * len(header)), *map(row, data)])


def write_csv(name, values):
    with (ROOT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=values[0].keys())
        out.writeheader()
        out.writerows(values)


def aggregate():
    train = rows("train")
    envs = {d["environment"] for d in train}
    terrains = {d["terrain"] for d in train}
    groups = {}
    detail = []
    for idx in sorted(ROOT.glob("*/index.jsonl")):
        name = idx.parent.name
        ds = rows(name)
        by = defaultdict(list)
        for d in ds:
            by[d["case"]["skill"]].append(d)
        for skill, part in [("*", ds), *sorted(by.items())]:
            inferred = sum(d["decisions"] for d in part)
            ticks = sum(d["frames"] - 20 - sum(t for a, t in d["case"].get("prefix", [])) for d in part)
            success = [
                d["success_tick"] - 20 - sum(t for a, t in d["case"].get("prefix", []))
                for d in part
                if d["success"]
            ]
            new = [d for d in part if d["terrain"] not in terrains]
            novel = [d for d in part if d["environment"] not in envs]
            stress = [d for d in part if d["case"].get("prefix")]
            summary = dict(
                group=name,
                skill=skill,
                n=len(part),
                hits=hits(part),
                terrain=len({d["terrain"] for d in part}),
                env=len({d["environment"] for d in part}),
                new=rate(new),
                new_env=rate(novel),
                prefix=rate(stress),
                control=ticks,
                decisions=inferred,
                frames=sum(d["frames"] for d in part),
                median_hit=st.median(success) if success else None,
                seconds=round(sum(d["seconds"] for d in part), 3),
                inference_us=round(sum(d["policy_s"] for d in part) * 1e6 / max(1, inferred), 1),
                failures=dict(Counter(tag for d in part for tag in d["diagnostic"]["labels"])),
            )
            detail.append(summary)
            if skill == "*":
                groups[name] = summary
    write_csv("breakdown", detail)
    (ROOT / "summary.json").write_text(json.dumps(groups, indent=2))
    return groups


def method_rows():
    result = []
    for p in sorted((ROOT / "models").glob("*.pt")):
        meta = json.loads(p.with_suffix(".json").read_text())
        c = meta["config"]
        seconds = meta["seconds"]
        epochs = len(meta["curve"])
        result.append(
            dict(
                name=p.stem,
                arm=c["arm"],
                seed=c["seed"],
                k=c["k"],
                examples=c["episodes"],
                decisions=c["decisions"],
                epochs=epochs,
                updates=epochs * ((c["episodes"] + 15) // 16),
                seconds=round(seconds, 3),
                train_samples_s=round(c["decisions"] * epochs / seconds),
                parameters=c["parameters"],
                checkpoint_bytes=p.stat().st_size,
                accuracy=round(meta["curve"][-1][2], 5),
                loss=round(meta["curve"][-1][1], 5),
            )
        )
    write_csv("models", result)
    return result


def skill_table(keys, names):
    groups = [rows(n) for n in names]
    data = [[k, *[rate([r for r in ds if r["case"]["skill"] == k]) for ds in groups]] for k in keys]
    return table(["技能", *[n.removesuffix("-test") for n in names]], data)


def event_table():
    records = []
    for path in sorted((ROOT / "models").glob("*-edges.json")):
        values = [d for d in json.loads(path.read_text()) if d["skill"] in TIMING]
        summed = Counter()
        for d in values:
            summed.update({k: v for k, v in d.items() if type(v) == int})
        records.append(dict(model=path.name.split("-edges")[0], **summed))
    write_csv("edges", records)

    def fmt(r, key):
        return f"{r[key + 'Miss']}/{r[key]} (+{r[key + 'False']})"

    return table(
        ["模型", "错动作 / 决策", "跳按下", "跳释放", "投掷按下", "跳保持 MAE", "邻域错 / 次"],
        [
            [
                r["model"],
                f"{r['wrong']}/{r['total']}",
                fmt(r, "jumpon"),
                fmt(r, "jumpoff"),
                fmt(r, "throw_itemon"),
                round(r["jumpHoldError"] / max(1, r["jumpHoldCount"]), 2),
                f"{r['nearWrong']}/{r['near']}",
            ]
            for r in records
        ],
    )


def contacts():
    """Closed-loop frame alignment of actual beam attachment and detachment."""

    def events(d):
        flags = [
            int("Beam" in s["animation"])
            for t in d["steps"]
            if t["decision"] >= 0
            for s in t["frames"]
            if s
        ]
        return np.diff(flags, prepend=0)

    teachers = {
        d["case"]["room"]: events(d)
        for d in trials("test")
        if d["success"] and d["case"]["skill"] in ("beam", "transfer", "combo")
    }
    results = []
    for model in ("local", "timed", "gru", "long", "mixed", "single", "weighted"):
        for d in trials(model + "-test"):
            c = d["case"]
            if c["room"] not in teachers:
                continue
            for label, v in (("attach", 1), ("release", -1)):
                a, b = [np.flatnonzero(f == v).tolist() for f in [teachers[c["room"]], events(d)]]
                results.append(
                    dict(
                        model=model,
                        skill=c["skill"],
                        room=c["room"],
                        event=label,
                        reference=a,
                        observed=b,
                        miss=max(0, len(a) - len(b)),
                        extra=max(0, len(b) - len(a)),
                        errors=[abs(i - j) for i, j in zip(a, b)],
                    )
                )
    write_csv("contacts", results)
    out = []
    for m in sorted({r["model"] for r in results}):
        for e in ("attach", "release"):
            part = [r for r in results if r["model"] == m and r["event"] == e]
            err = [v for r in part for v in r["errors"]]
            out.append(
                [
                    m,
                    e,
                    len(part),
                    sum(len(r["reference"]) for r in part),
                    sum(r["miss"] for r in part),
                    sum(r["extra"] for r in part),
                    round(st.mean(err), 2) if err else "—",
                ]
            )
    return table(["模型", "事件", "题", "教师事件", "缺少", "多出", "匹配 MAE 帧"], out)


def comparisons():
    out = []
    for prefix, keys in (
        ("local", None),
        ("timed", None),
        ("gru", None),
        ("long", None),
        ("active", None),
        ("uniform", None),
        ("recovery", None),
        ("timed", TIMING),
        ("single", TIMING),
        ("mixed", TIMING),
        ("weighted", TIMING),
        ("local", FIELD),
        ("goal", FIELD),
        ("d0", FIELD),
        ("d8", FIELD),
        ("d9", FIELD),
        ("log", FIELD),
    ):
        data = []
        for suffix in ("", "23", "47"):
            name = "aggregate" if prefix == "recovery" and not suffix else prefix + suffix
            ds = subset(name + "-test", keys)
            data.append(hits(ds))
        out.append([prefix, len(ds), *data, round(st.mean(data), 2), round(st.stdev(data), 2)])
    return table(["模型", "每种子题数", "11", "23", "47", "均值", "样本标准差"], out)


def report():
    aggregate()
    method_rows()
    keys = sorted({d["case"]["skill"] for d in rows("test")})
    baseline = [
        "teacher-fixed",
        "teacher-adaptive",
        "local11-fixed",
        "local11-adaptive",
        "timed11-fixed",
        "timed11-adaptive",
    ]
    text = [
        "# Phase 3 分项结果",
        "命中数以独立实机回合计算。相同题集跨种子重复，标准差按 3 个种子的命中数计算。各组与技能的帧数、耗时、推理开销、失败分布、扰动与新几何子集见本机 outputs/phase3/breakdown.csv，训练预算见 models.csv。",
        "## 旧题预算复测",
        skill_table(sorted({d["case"]["skill"] for d in rows("teacher-fixed")}), baseline),
        "## 程序化数据与闭环测试",
        "test 列为教师。同一行测试分母 4。训练分母为生成数，训练动作只采成功示范。",
        skill_table(
            keys,
            [
                "train",
                "valid",
                "test",
                "local-test",
                "timed-test",
                "gru-test",
                "long-test",
                "active-test",
                "aggregate-test",
            ],
        ),
        "## 重复实验",
        "80 题为全组，36 题为九项关键时序，24 题为六项空间对照。recovery 为成功接管后缀聚合。",
        comparisons(),
        "## 时间分辨率",
        skill_table(TIMING, [n + "-test" for n in ("timed", "single", "mixed", "weighted")]),
        "## 教师轨迹上的关键帧",
        "仅统计时序九项的成功教师。边沿列是漏报 / 真实事件，括号为误报。保持误差以决策为单位，未配对按长度零处理。邻域为每类边沿前后一个决策，跨类可重复计数。拾取键无正例。",
        event_table(),
        "## 闭环抓杆与离杆",
        "采用含 Beam 的动画进入和退出，按发生顺序配对。K1、混合及加权组只评杆间转移。接触时间也受前序运动影响。",
        contacts(),
        "## 仅给最终目标",
        "按原版头块格，独立于技能专用终止条件。",
        skill_table(
            ["pipe", "combo", "transfer", "shore", "detour", "channel", "double"],
            [
                "auto-" + k
                for k in ("local11", "timed11", "direct", "noid", "A3", "A4", "learned", "topology")
            ],
        ),
        "## 新组合与双入口",
        skill_table(
            ["pipepole", "wetpole", "twogap"], ["join-" + k for k in ("A4", "topology", "compose")]
        ),
        skill_table(["pipe"], ["fork-" + k for k in ("d0", "d2", "d8", "d9", "rank", "blend", "A4")]),
        "## 反向输入八帧后交还控制",
        skill_table(
            keys,
            [
                "perturb-" + k
                for k in ("teacher", "size4", "size16", "size32", "timed", "aggregate", "long")
            ],
        ),
    ]
    Path("docs/phase3_tables.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")


if __name__ == "__main__":
    report()
