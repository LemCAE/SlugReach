"""Plot fitted accuracy separately from closed-loop evaluations."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .native import ROOT


def plot():
    data = json.loads((ROOT/"summary.json").read_text())
    groups = data["groups"]
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c9d4dc", "text.color": "#152b3b",
                         "xtick.color": "#40596b", "ytick.color": "#40596b",
                         "axes.labelcolor": "#40596b", "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    colors = ["#135c88", "#c06430", "#148273", "#8260a5", "#597083"]
    a, b, c, d = axes.flat
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3eaef")
        ax.set_ylim(0, 105)
    for i, (name, label) in enumerate(zip(["local11", "d911", "dag11", "timed11"],
                                          ["BC", "D9", "状态聚合", "时序"])):
        curve = json.loads((ROOT/"models"/(name+".json")).read_text())["curve"]
        a.plot([t[0] for t in curve], [t[2]*100 for t in curve], color=colors[i], label=label)
        vals = [groups[f"{name}-{s}"]["hits"] for s in ("valid", "test", "clean", "stress")]
        b.bar([x+.19*(i-1.5) for x in range(4)], [v/30*100 for v in vals], .17, color=colors[i], label=label)
    a.set_ylim(80, 101)
    a.set_xlabel("训练轮次")
    a.legend(frameon=False, ncol=2, loc="lower right")
    b.set_xticks(range(4), ["验证", "留出", "干净起步", "扰动起步"])
    b.set_ylim(0, 118)
    b.legend(frameon=False, ncol=4, loc="upper center", fontsize=9)
    for i, arm in enumerate(("goal", "local", "d0", "d8", "d9")):
        pts = [sum(groups[f"{arm}{seed}-{s}-paired"]["hits"] for s in ("test", "stress"))/24*100
               for seed in (11, 23, 47)]
        c.bar(i, sum(pts)/3, color=colors[i], alpha=.8, width=.65)
        c.scatter([i-.13, i, i+.13], pts, c="#152b3b", s=28, edgecolors="white", zorder=4)
    c.set_xticks(range(5), ["目标", "局部地形", "D0", "D8", "D9"])
    for i, key in enumerate(("long-none", "long-9")):
        curve = data["curves"][key]
        d.plot(curve["x"], [v/6*100 for v in curve["y"]], color=colors[i],
               ls=["-", "--"][i], marker=["o", "s"][i], fillstyle="none",
               markersize=[8, 5][i], label=["无塑形", "D9 塑形"][i])
    d.legend(frameon=False, loc="lower left")
    d.set_xlabel("实机训练决策数")
    for ax, title in zip(axes.flat, ("A   示范动作分类准确率 (%)", "B   闭环成功率 · 每组 30 题 (%)",
                                      "C   观测对照 · 每点一个种子，24 题 (%)", "D   延长训练 · 每次验证 6 题 (%)")):
        ax.set_title(title, loc="left", pad=10, weight="bold")
    fig.savefig(ROOT/"curves.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    plot()
