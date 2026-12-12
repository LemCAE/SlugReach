"""Separate outcome rates from optimization diagnostics. No interpolation across seeds."""

import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from .core import ROOT
from .results import TIMING, hits, rows, subset

BLUE, ORANGE, GREEN, GRAY, PURPLE = "#175982", "#bd562b", "#138071", "#45586a", "#785199"


def figure():
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#cbd4dd",
            "text.color": "#142f41",
            "xtick.color": GRAY,
            "ytick.color": GRAY,
            "axes.labelcolor": GRAY,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.22, h_pad=0.18)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dee7ee")
        ax.tick_params(length=0, pad=6)
    return fig, axes.flat


def title(ax, text):
    ax.set_title(text, loc="left", fontweight="bold", fontsize=12, pad=12)


def save(fig, name, output=None):
    dest = ROOT / (name + ".png") if output is None else output
    fig.savefig(dest, dpi=140)
    plt.close(fig)
    if output is None:
        shutil.copyfile(dest, Path("docs") / dest.name)


def rates(names, predicate):
    result = []
    for name in names:
        group = [d for d in rows(name + "-test") if predicate(d)]
        result.append(100 * hits(group) / len(group))
    return result


def bc(output=None):
    fig, (a, b, c, d) = figure()
    train = rows("train")
    geometries = {r["terrain"] for r in train}
    names = ["size4", "size16", "size32", "timed"]
    labels = ["4", "16", "32", "64"]
    all_rows = lambda t: True
    for label, filter_, color in (
        ("全部 80", all_rows, BLUE),
        ("新几何 56", lambda t: t["terrain"] not in geometries, GREEN),
        ("扰动 20", lambda t: bool(t["case"].get("prefix")), ORANGE),
    ):
        a.plot(labels, rates(names, filter_), "o-", color=color, label=label, ms=6)
    a.plot(
        labels,
        [5 * hits(rows("perturb-" + name)) for name in names],
        "s--",
        label="后退 20",
        color=PURPLE,
    )
    a.set_xlabel("每技能生成上限")
    title(a, "A  数据规模与闭环命中率 (%)")
    a.legend(frameon=False, ncol=2, loc="lower center")
    xs = []
    for model in names:
        meta = json.loads((ROOT / "models" / (model + ".json")).read_text())
        xs.append(str(meta["config"]["episodes"]))
    b.plot(xs, rates(names, all_rows), "o-", color=BLUE, label="128 / 96")
    b.plot(xs, rates(["small" + x for x in labels], all_rows), "s--", color=PURPLE, label="48 / 32")
    b.set_xlabel("实际成功示范数")
    title(b, "B  隐层宽度与闭环命中率 (%)")
    b.legend(frameon=False, loc="lower right")
    for ax in (a, b):
        ax.set_ylim(0, 100)
    for ax, labels_, arms_, cases in (
        (c, ["普通", "时序", "GRU", "时序 48 轮"], ["local", "timed", "gru", "long"], None),
        (d, ["K2", "K1", "混合", "K2 加权"], ["timed", "single", "mixed", "weighted"], TIMING),
    ):
        for j, arm in enumerate(arms_):
            yy = [hits(subset(arm + seed + "-test", cases)) for seed in ("", "23", "47")]
            ax.bar(j, np.mean(yy), width=0.65, color="#c1dce8")
            for offset, value, color in zip((-0.14, 0, 0.14), yy, (BLUE, ORANGE, GREEN)):
                ax.scatter(j + offset, value, c=color, s=36, zorder=3)
        ax.set_xticks(range(len(labels_)), labels_)
        ax.set_ylim(0, 80 if cases is None else 36)
        ax.set_xlabel("每组三点从左至右为种子 11、23、47")
    title(c, "C  时序结构 · 80 题命中数")
    title(d, "D  时间分辨率 · 36 题命中数")
    save(fig, "phase3_learning", output)


def reinforcement(output=None):
    fig, (a, b, c, d) = figure()
    for arm, label, color, marker in ((0, "无塑形", BLUE, "o"), (9, "D9", ORANGE, "s")):
        name = f"ppo{arm}s11"
        curve = json.loads((ROOT / name / "curve.json").read_text())["curve"]
        checkpoints = [0, *range(20, 197, 20), 196]
        a.plot(
            np.array(checkpoints) * 0.512,
            [hits(rows(name + "-v" + str(i))) for i in checkpoints],
            color=color,
            marker=marker,
            markersize=6 if arm else 9,
            fillstyle="none",
            label=label,
        )
        for ax, metric in ((b, "raw"), (c, "kl"), (d, "entropy")):
            values = [
                sum(t["raw"] for t in r["episodes"]) if metric == "raw" else r[metric] for r in curve
            ]
            groups = [values[i : i + 7] for i in range(0, 196, 7)]
            ax.plot(np.arange(7, 197, 7) * 0.512, [np.mean(t) for t in groups], color=color, label=label)
    for ax, label in zip(
        (a, b, c, d),
        (
            "A  贪心验证命中数 / 8",
            "B  每 512 决策的训练命中次数",
            "C  更新前后 KL 散度",
            "D  采样策略熵",
        ),
    ):
        title(ax, label)
        ax.set_xlabel("累计实机决策（千）")
        ax.set_ylim(bottom=0)
    a.set_ylim(0, 8.6)
    a.legend(frameon=False, loc="lower left")
    for ax in (b, c, d):
        ax.text(0.98, 0.04, "7 轮分组均值", ha="right", transform=ax.transAxes, color=GRAY, fontsize=9)
    save(fig, "phase3_ppo", output)


if __name__ == "__main__":
    bc()
    reinforcement()
