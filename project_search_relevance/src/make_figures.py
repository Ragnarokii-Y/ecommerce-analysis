"""Produce the six report PDFs from the committed metrics and audit tables."""

import itertools
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib import pyplot as plt

from .business_analysis import MODELS, ROOT

NAVY, JADE, RUST, GRAY = "#173F4F", "#087D75", "#BD5725", "#557388"


def configure():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    candidates = [
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "PingFang SC",
        "SimHei",
        "Source Han Sans CN",
        "WenQuanYi Zen Hei",
    ]
    chinese = next((name for name in candidates if name in installed), None)
    if not chinese:
        raise RuntimeError("Install a Chinese font, e.g. Noto Sans CJK SC, and restart.")
    plt.rcParams.update(
        {
            "font.family": ["DejaVu Sans", chinese],
            "font.size": 11,
            "text.color": NAVY,
            "xtick.color": NAVY,
            "ytick.color": NAVY,
            "axes.labelcolor": NAVY,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#A7BBC1",
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "axes.axisbelow": True,
            "pdf.fonttype": 42,
            "grid.color": "#DDE7E9",
            "grid.linewidth": 0.7,
            "legend.frameon": False,
        }
    )


def generate(root, out):
    configure()
    out.mkdir(parents=True, exist_ok=True)
    t = root / "tables"

    def save(fig, name):
        fig.savefig(
            out / (name + ".pdf"),
            bbox_inches="tight",
            pad_inches=0.05,
            metadata={"CreationDate": None, "ModDate": None},
        )
        plt.close(fig)

    def legend(ax, n=2):
        ax.legend(
            ncol=n,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            borderaxespad=0.05,
            columnspacing=1.6,
            handlelength=1.5,
        )

    def chart(height=2.5):
        f, a = plt.subplots(figsize=(7.65, height))
        a.grid(axis="y")
        return f, a

    fig, ax = chart(2.05)
    for i, (folder, name, color) in enumerate(
        [(t, "ESCI", JADE), (t / "home_depot", "Home Depot", NAVY)]
    ):
        ap = (
            pd.read_csv(folder / "model_comparison.csv")
            .set_index("model_name")
            .loc[list(MODELS), "ap"]
        )
        bars = ax.bar(np.arange(3) + (i - 0.5) * 0.335, np.diff(ap), 0.31, color=color, label=name)
        ax.bar_label(bars, labels=[f"{v:+.4f}" for v in np.diff(ap)], padding=2, fontsize=10)
    ax.set_xticks(range(3), ["M0 → M1", "M1 → M2", "M2 → M3"])
    ax.axhline(0, lw=0.9, color=GRAY)
    ax.set_ylim(-0.045, 0.17)
    ax.set_yticks([0, 0.05, 0.10, 0.15])
    ax.set_ylabel("测试 AP 变化")
    legend(ax)
    save(fig, "model_gain")

    data = pd.read_csv(t / "audit_budget.csv")
    esci = data.query("dataset=='esci' and split=='test'")
    fig, ax = chart(2.35)
    for i, (goal, name, color) in enumerate(
        [("broad", "综合审核（非 E）", JADE), ("I", "专项审核（I）", RUST)]
    ):
        sub = esci[(esci.pct == 20) & (esci.goal == goal)].sort_values("model")
        delta = np.diff(sub.hits)
        bars = ax.bar(np.arange(3) + (i - 0.5) * 0.34, delta, 0.32, color=color, label=name)
        ax.bar_label(bars, labels=[f"{v:+,}" for v in delta], padding=3)
    ax.set_xticks(range(3), ["M0 → M1", "M1 → M2", "M2 → M3"])
    ax.axhline(0, color=GRAY, lw=0.9)
    ax.set_ylabel("发现量变化（条）")
    ax.set_ylim(-1100, 5300)
    ax.set_yticks([0, 1500, 3000, 4500])
    legend(ax)
    save(fig, "audit_comparison")

    fig, ax = chart(2.7)
    frame = pd.read_csv(t / "value_weights.csv")
    lo, hi = frame.crossover.min(), frame.crossover.max()
    ax.axvspan(lo, hi, color="#F9EEDB", alpha=0.85)
    ax.axhline(0, color=GRAY, lw=0.8)
    for split, name, color in [("validation", "验证集", NAVY), ("test", "测试集", RUST)]:
        w = frame[frame.split == split]
        x = w.crossover.iloc[0]
        ax.plot(w.weight, w.delta_per_1000, color=color, label=name, lw=2.2)
        ax.scatter([x], [0], color=color, zorder=4, s=30)
        ax.annotate(f"{x:.2f}", (x, 0), xytext=(5, 6), textcoords="offset points", color=color)
    ax.text((lo + hi) / 2, 16, "两组选择不同", ha="center", fontsize=10)
    ax.text(0.05, 24, "M3 占优", color=JADE)
    ax.text(0.05, -25, "M2 占优", color=GRAY)
    ax.set(
        xlim=(0, 6),
        ylim=(-29, 29),
        ylabel="每千次审核价值差",
        xlabel="一条 I 相对于一条 S 或 C 的价值倍数 w",
    )
    legend(ax)
    save(fig, "value_tradeoff")

    fig, ax = chart(2.3)
    endpoints = [0, 1, 5, 10, 20, 30]
    for i, (g, m, color, label) in enumerate(
        [("broad", "M3", JADE, "M3 综合审核"), ("I", "M2", RUST, "M2 专项审核")]
    ):
        part = esci[(esci.model == m) & (esci.goal == g)].set_index("pct").loc[endpoints]
        marginal = 100 * np.diff(part.hits) / np.diff(part.k)
        bars = ax.bar(np.arange(5) + (i - 0.5) * 0.38, marginal, 0.36, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=10)
    ax.set_xticks(range(5), [f"{a}–{b}%" for a, b in itertools.pairwise(endpoints)])
    ax.set(ylabel="新增名额命中率（%）", ylim=(0, 105), xlabel="按审核顺序划分的候选区间")
    legend(ax)
    save(fig, "audit_budget")

    fig, ax = chart(1.95)
    costs = pd.read_csv(t / "cost_sensitivity.csv")
    for i, (g, label, color) in enumerate([("broad", "综合审核", JADE), ("I", "专项审核", RUST)]):
        group = costs[(costs.dataset == "esci") & (costs.goal == g)]
        x = np.arange(len(group))
        ax.scatter(
            x + (i - 0.5) * 0.14, group.pct, s=58, label=label, color=color, marker=["o", "D"][i]
        )
    ax.set_xticks(x, group.c)
    ax.set_yticks([0, 5, 10, 20, 30])
    ax.set(ylabel="所选审核比例（%）", ylim=(-2, 34), xlabel="遗漏代价倍数 c（离散情景）")
    legend(ax)
    save(fig, "cost_policy")

    fig, ax = chart(2.75)
    pr = pd.read_csv(t / "pr_points.csv")
    for i, (m, color) in enumerate(zip(MODELS, [GRAY, RUST, NAVY, JADE])):
        p = pr[(pr.split == "test") & (pr.model_name == m)]
        ax.plot(p.recall, p.precision, color=color, label=f"M{i}", lw=1.7)
    ax.set(xlabel="E 类召回率", ylabel="插值精确率", xlim=(0, 1), ylim=(0.38, 1.02))
    legend(ax, 4)
    save(fig, "pr_curve")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--results-root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    generate(args.results_root, args.out or args.results_root / "figures")
