"""Budget-aware summaries of real probes, PPO traces and spatial diagnostics."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from .core import ROOT
from .results import hits, rate, rows, subset, table, write_csv


def load(file):
    return json.loads((ROOT / file).read_text())


def room_rows(split):
    records = []
    sources = ("rooms-" + split,)
    if split != "regression":
        sources += ("rooms-" + split + "-advanced", "rooms-" + split + "-compose")
    for folder in sources:
        replay = load(folder.replace("rooms-", "recheck-") + "/replay.json")
        for row in load(folder + "/routes.json"):
            c = row["case"]
            ok = row["status"] == "REACHABLE"
            last = row["evidence"][-1]
            receipt = replay[last["file"]] if ok else {}
            records.append(
                dict(
                    split=split,
                    source=c["source"],
                    method=row["method"],
                    skill=c["skill"],
                    success=ok,
                    single=row["evidence"][0]["status"] == "REACHABLE",
                    retries=len(row["evidence"]) - 1,
                    decisions=row["decisions"],
                    first=row["first"],
                    frames=sum(e["frames"] for e in row["evidence"]),
                    exact=receipt.get("exact"),
                    replay=receipt.get("hit"),
                    failure=last["failure"],
                    file=folder + "/" + last["file"],
                )
            )
    return records


def room_summary(split):
    data = room_rows(split)
    write_csv("directed-" + split, data)
    by = defaultdict(list)
    per = defaultdict(dict)
    for r in data:
        by[r["method"]].append(r)
        per[r["source"]][r["method"]] = r
    summary = []
    for method, ds in by.items():
        successes = [r for r in ds if r["success"]]
        attempts = [r["first"] for r in successes]
        summary.append(
            [
                method,
                len(ds),
                sum(r["single"] for r in ds),
                len(successes),
                sum(r["retries"] for r in ds),
                round(median(attempts), 1) if attempts else "—",
                sum(r["frames"] for r in ds),
                sum(r["replay"] for r in successes),
                sum(r["exact"] for r in successes),
            ]
        )
    found = {r["source"] for r in data if r["success"]}
    verified = {r["source"] for r in data if r["replay"]}
    exact = {r["source"] for r in data if r["exact"]}
    grid = [
        [source, next(iter(m.values()))["skill"], *[m[k]["first"] or "·" for k in by]]
        for source, m in per.items()
    ]
    return "\n\n".join(
        [
            f"发现 {len(found)}/{len(per)}，同输入再次命中 {len(verified)}，双块逐帧精确 {len(exact)}。按房间取所有方法的并集。",
            table(
                [
                    "方法",
                    "任务",
                    "首轮",
                    "总命中",
                    "重试数",
                    "首达决策中位",
                    "控制帧总数",
                    "复命中",
                    "精确",
                ],
                summary,
            ),
            table(["房间", "类别", *by], grid),
        ]
    )


def room_report():
    parts = [
        "# 原版房间定向结果",
        "表内预算为实际控制段，含重试，不含每次 reset 后的 20 帧中立预热。首达决策为成功路径的累计消耗。· 表示 UNKNOWN。同一个候选可被多个排序器选中，按各算法独立计费，实机记录按动作策略复用。复命中与精确均只统计原成功路线。",
    ]
    for split, title in (("test", "独立测试"), ("valid", "验证"), ("regression", "历史回归")):
        parts.extend(["## " + title, room_summary(split)])
    Path("docs/phase3_rooms.md").write_text("\n\n".join(parts) + "\n", encoding="utf-8")


def reinforcement():
    summary, raw = [], []
    for seed in (11, 23, 47):
        for arm in (0, 9):
            name = f"ppo{arm}s{seed}"
            data = load(name + "/curve.json")
            curve = data["curve"]
            checks = []
            for i in [0, *range(20, len(curve) + 1, 20)] + ([len(curve)] if len(curve) % 20 else []):
                checks.append(hits(rows(name + "-v" + str(i))))
            for j, r in enumerate(curve):
                e = r["episodes"]
                raw.append(
                    dict(
                        group=name,
                        round=j + 1,
                        **{k: v for k, v in r.items() if k != "episodes"},
                        raw_reward=sum(t["raw"] for t in e),
                        bonus=sum(t["shaping"] for t in e),
                        truncated=sum(t["end"] == "cut" for t in e),
                        timeouts=sum(t["end"] == "timeout" for t in e),
                    )
                )
            summed = [r for r in raw if r["group"] == name]
            test = rows(name + "-r" + str(len(curve)) + "-test")
            summary.append(
                [
                    name,
                    sum(t["decisions"] for t in curve),
                    sum(t["frames"] for t in curve),
                    sum(t["updates"] for t in curve),
                    round(sum(t["seconds"] for t in curve), 1),
                    round(sum(r["raw_reward"] for r in summed)),
                    round(sum(r["bonus"] for r in summed), 2),
                    "/".join(map(str, checks)),
                    rate(test),
                ]
            )
    write_csv("optimization", raw)
    report = [
        table(
            ["组", "决策", "控制帧", "更新", "秒", "原始命中", "净塑形和", "历次验证 / 8", "留出"],
            summary,
        )
    ]
    report.append(
        table(
            [
                "组",
                "KL 均值",
                "平均熵",
                "平均梯度范数",
                "平均参数变化 L2",
                "平均价值 MSE",
                "贪心翻转总次",
                "最大 logp 差",
            ],
            [
                [
                    name,
                    *[
                        f"{mean(t[k] for t in raw if t['group'] == name):.5f}"
                        for k in ("kl", "entropy", "grad", "delta", "critic")
                    ],
                    sum(t["changed"] for t in raw if t["group"] == name),
                    f"{max(t['logp_error'] for t in raw if t['group'] == name):.3g}",
                ]
                for name, *_ in summary
            ],
        )
    )
    tasks = ("gap", "pounce", "transfer", "wall")
    comparisons = [
        "ppobcs11-test",
        "continued-test",
        "ppo0s11-r196-test",
        "ppo9s11-r196-test",
        "timed-test",
        "long-test",
    ]
    report.append(
        table(
            ["控制器", *tasks, "合计"],
            [
                [name, *[rate(subset(name, [k])) for k in tasks], rate(subset(name, tasks))]
                for name in comparisons
            ],
        )
    )
    Path("docs/phase3_rl.md").write_text(
        "# 强化学习实测\n\n验证在更新前、每 20 轮与末轮执行。耗时含回合重置、采样、压缩及优化，不含验证和检查点写入。每轮每技能配额 128 次。原始命中是所有训练片段中完成任务的次数，配额截断和重置会影响计数，不能当作成功率。\n\n"
        + "\n\n".join(report)
        + "\n",
        encoding="utf-8",
    )


def spatial():
    data = load("spatial.json")
    out = []
    for v in range(10):
        ds = [d for d in data if d["version"] == v]

        def mid(k):
            values = [d[k] for d in ds if d[k] != None]
            return f"{median(values):.4g}" if values else "—"

        tiny = sum(d["tiny"] for d in ds)
        positive = sum(d["positive"] for d in ds)
        out.append(
            [
                v,
                sum(d["zeros"] for d in ds),
                sum(d["numeric_zeros"] for d in ds),
                f"{100 * tiny / positive:.2f}%",
                mid("far_median"),
                mid("curvature"),
                f"{max(d['residual'] or 0 for d in ds):.3g}",
                sum(d["converged"] is False for d in ds),
            ]
        )
    return table(
        ["D", "零格", "数值零", "微小正值占比", "远场中位", "曲率 P90", "最大残差", "超阈房间"], out
    )


if __name__ == "__main__":
    reinforcement()
    room_report()
