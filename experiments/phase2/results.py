"""Build auditable tables from native trials, checking pairings and physical traces."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from . import real, skills
from .native import ROOT, read, trials
from .suite import SEEDS, PROBES
from .rl import COURSE

MODELS = ("expert", "local11", "dag11", "d911", "timed11")
SPLITS = ("valid", "test", "clean", "stress")
ARMS = ("goal", "local", "d0", "d8", "d9")


def check(d):
    n = 0
    for step in d["steps"]:
        for f in step["frames"]:
            n += 1
            if (f["tick"] != n or f["game_clock"] != d["initial"]["game_clock"]+n
                    or f["requested"] != step["action"] or f["room"] != d["case"]["room"]):
                raise ValueError(d["case"])
    if n != d["frames"] or d["success"] != (d["status"] == "REACHABLE"):
        raise ValueError("Invalid trace summary")


def collect(folder):
    rows = []
    for d in trials(folder):
        check(d)
        rows.append({k: v for k, v in d.items() if k not in ("steps", "initial")})
    if not rows:
        raise FileNotFoundError(folder)
    return rows


def stats(rows):
    return dict(n=len(rows), hits=sum(d["success"] for d in rows),
                decisions=sum(d["decisions"] for d in rows), frames=sum(d["frames"] for d in rows),
                seconds=sum(d["seconds"] for d in rows), policy_s=sum(d["policy_s"] for d in rows),
                ends=dict(Counter(d["end"] for d in rows)))


def counts(rows):
    return f"{sum(d['success'] for d in rows)}/{len(rows)}"


def paired(a, b):
    def identities(rows):
        return [(r["terrain"], r["case"], r["k"], r["game"], r["digital_axes"]) for r in rows]
    if identities(a) != identities(b):
        raise ValueError("Unmatched cases")


def skill_table(groups):
    training = groups["expert-train"]
    seen = {d["terrain"] for d in training}
    lines = ["# 原版物理分项结果", "", "每项按验证、留出、干净起步、扰动起步排列，✓ 表示命中，· 表示未命中。新地形按桥接地形哈希与训练集比较，不含水位、重力、起点和目标。", "",
             "| 技能 | 教师训练 | 留出新地形 | 教师 | BC | 聚合 | D9 | 时序 |",
             "|---|---|---|---|---|---|---|---|"]
    for i, skill in enumerate(skills.SKILLS):
        row = [skill, counts([r for r in training if r["case"]["skill"] == skill]),
               "是" if groups["expert-test"][i]["terrain"] not in seen else "否"]
        for model in MODELS:
            marks = ""
            for split in SPLITS:
                d = groups[model+"-"+split][i]
                if d["case"]["skill"] != skill:
                    raise ValueError(skill)
                marks += "✓" if d["success"] else "·"
            row.append(marks)
        lines.append("| " + " | ".join(row) + " |")
    lines.extend(["", "| 方法 | 验证 | 留出 | 仅新地形 | 干净 | 扰动 | 干净成功转失败 | 干净失败转成功 |",
                  "|---|---|---|---|---|---|---|---|"])
    for model in MODELS:
        valid, test, clean, stress = [groups[model+"-"+s] for s in SPLITS]
        pairs = Counter((a["success"], b["success"]) for a, b in zip(clean, stress, strict=True))
        new = [r for r in test if r["terrain"] not in seen]
        lines.append(f"| {model} | {counts(valid)} | {counts(test)} | {counts(new)} | {counts(clean)} | {counts(stress)} | {pairs[True,False]} | {pairs[False,True]} |")
    return lines


def observation_table(groups):
    lines = ["", "## 等容量观测对照", "", "列内依次为训练种子 11、23、47，每种子每组 12 题，管道列合计两种状态下的 6 次。", "",
             "| 观测 | 留出 | 扰动 | 管道 | 组合 |", "|---|---|---|---|---|"]
    for arm in ARMS:
        cells = [arm]
        all_rows = []
        for split in ("test", "stress"):
            scores = []
            for seed in SEEDS:
                folder = f"{arm}{seed}-{split}-paired"
                rows = groups[folder]
                ref = [d for d in groups["expert-"+split] if d["case"]["skill"] in PROBES]
                paired(ref, rows)
                scores.append(str(stats(rows)["hits"]))
                all_rows.extend(rows)
            cells.append(" / ".join(scores))
        for skill in ("pipe", "combo"):
            cells.append(counts([r for r in all_rows if r["case"]["skill"] == skill]))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def reinforcement(groups):
    lines = ["", "## 奖励对照", "", "验证曲线为固定 6 题命中数，AUC 是梯形积分除以总决策数和题数。达标指首次至少 5/6，横线表示观察期内未到。", "",
             "| 组 | 0 / 576 / 1152 | AUC | 达标决策数 | 留出 | 原始奖励和 | 塑形和 | 训练秒 |",
             "|---|---|---|---|---|---|---|---|"]
    curves = {}
    for path in sorted((ROOT/"models").glob("rl-*.json")):
        m = json.loads(path.read_text())
        name = m["name"]
        x = [0] + [row["decisions"] for row in m["curve"]]
        if x != [0, 576, 1152]:
            raise ValueError(name)
        y = []
        for point in x:
            rows = groups[f"{name}-v{point}"]
            paired([r for r in groups["expert-valid"] if r["case"]["skill"] in COURSE], rows)
            y.append(stats(rows)["hits"])
        ref = [r for r in groups["expert-test"] if r["case"]["skill"] in COURSE]
        paired(ref, groups[name+"-test"])
        area = sum((b-a)*(c+d)/2 for a,b,c,d in zip(x,x[1:],y,y[1:]))/x[-1]/len(COURSE)
        crossing = next((i for i,j in zip(x,y) if j >= 5), "—")
        episodes = [e for epoch in m["curve"] for e in epoch["episodes"]]
        if Counter({s: sum(e["decisions"] for e in episodes if e["skill"] == s) for s in COURSE}) != Counter({s:192 for s in COURSE}):
            raise ValueError("Unequal training quotas")
        raw = sum(e["raw"] for e in episodes)
        bonus = sum(e["shaping"] for e in episodes)
        curves[name] = dict(x=x, y=y, area=area, crossing=crossing, raw=raw, shaping=bonus)
        lines.append(f"| {name} | {' / '.join(map(str,y))} | {area:.3f} | {crossing} | {counts(groups[name+'-test'])} | {raw:.0f} | {bonus:.3f} | {m['seconds']:.2f} |")
    return lines, curves


def timing(groups):
    lines = ["", "## 时序特征等维复验", "", "每格依次列出种子 11、23、47 的命中数。事件子集为原地跳、蓄力跳、竖杆转移、墙跳。", "",
             "| 输入 | 留出 /4 | 扰动 /4 | 连续组合 /6 |", "|---|---|---|---|"]
    for arm in ("padded", "timed"):
        cells = [arm]
        for label in ("test", "stress", "chain"):
            scores = []
            for seed in SEEDS:
                def key(name):
                    model = name+str(seed)
                    return "chain-"+model if label == "chain" else model+"-"+label+"-events"
                rows = groups[key(arm)]
                paired(groups[key("padded")], rows)
                scores.append(str(stats(rows)["hits"]))
            cells.append(" / ".join(scores))
        lines.append("| "+" | ".join(cells)+" |")
    return lines


def routes(folder):
    rows = json.loads((ROOT/folder/"routes.json").read_text())
    methods = list(dict.fromkeys(row["method"] for row in rows))
    grouped = defaultdict(dict)
    for row in rows:
        c = row["case"]
        for e in row["evidence"]:
            path = ROOT/folder/e["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != e["sha256"]:
                raise ValueError(path)
            d = read(path)
            check(d)
            if "source" in c:
                real.audit(d)
        if d["status"] != row["status"] or d["case"] != c:
            raise ValueError(c)
        grouped[c.get("source", c["skill"])][row["method"]] = row["first"]
    lines = ["", "## "+folder, "", "命中时列出累计决策数，· 表示 UNKNOWN。搜索最多三轮，其他方法一轮。", "",
             "| 房间或技能 | " + " | ".join(methods) + " |", "|---|"+"---|"*len(methods)]
    for label, group in grouped.items():
        lines.append("| "+label+" | "+" | ".join(str(group[m] or "·") for m in methods)+" |")
    lines.append("| 命中 | "+" | ".join(str(sum(g[m] is not None for g in grouped.values())) for m in methods)+" |")
    return lines


def main():
    groups = {p.parent.name: collect(p.parent.name) for p in ROOT.glob("*/index.jsonl")
              if p.parent.name.startswith(("expert-", "local", "goal", "d0", "d8", "d9", "dag", "solo", "timed", "padded", "rl-", "long-", "c2-", "chain-"))}
    for split in SPLITS:
        for model in MODELS:
            paired(groups["expert-"+split], groups[model+"-"+split])
    lines = skill_table(groups)+observation_table(groups)+timing(groups)
    table, curves = reinforcement(groups)
    lines.extend(table)
    lines += ["", "### 单种子延长实验", "", "每 576 决策独立验证 6 题，含初始分数。"]
    for name in ("long-none", "long-9"):
        y = [stats(groups[f"{name}-v{i*576}"])["hits"] for i in range(9)]
        area = (sum(y)-.5*(y[0]+y[-1]))/48
        curves[name] = dict(x=list(range(0,4609,576)), y=y, area=area)
        lines.append(f"- {name} 曲线 {' / '.join(map(str,y))}，AUC {area:.3f}，留出 {counts(groups[name+'-test'])}。")
    for folder in ("blind", "c6"):
        lines.extend(routes(folder))
    summary = dict(groups={k: stats(v) for k,v in groups.items()}, curves=curves)
    (ROOT/"summary.json").write_text(json.dumps(summary, indent=2))
    (ROOT/"tables.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
