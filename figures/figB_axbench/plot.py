"""Appendix B: AxBench overall score (harmonic mean of concept, instruction and fluency judge scores, 0-2) on 30
held-out concepts, Gemma-2-2B-it. Error bars: 95% bootstrap intervals over concepts. Reads data/test_scores.csv (rows:
1 logit matching, 2 soft-label matching, 3 text matching, 4 PrOSV, 5 RePS, 6b prompt-contrast mean, 6 answer-contrast
mean, 8 prompt, 7 prompt x3 amplified, 9 base); writes axbench-min.svg / .png.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt  # noqa: E402

import style  # noqa: E402

HERE = Path(__file__).resolve().parent
P = style.PALETTE
ROWS = [("1", "logit\nmatching", P["logit"]), ("2", "soft-label\nmatching", "#fdf3e8"),   # Figure 4's T = 1 colour
        ("3", "text\nmatching\n(PrOSV-like)", P["text"]), ("4", "PrOSV\n(SimPO)", P["other"]),
        ("5", "RePS", P["other"]), ("6b", "mean diff.\n(prompts)", P["mean"]), ("6", "mean diff.\n(answers)", P["mean"]), ("8", "prompt", P["teacher"]),
        ("7", "prompt\n×3 ampl.", P["teacher"]), ("9", "base", P["base"])]
GROUPS = [("Header vectors", 0, 2), ("Other vectors", 3, 6), ("No vector", 7, 9)]   # (name, first bar, last bar)


def main():
    style.setup(**{"hatch.linewidth": 0.6})
    data = {r["row"]: r for r in csv.DictReader((HERE / "data" / "test_scores.csv").open())}
    fig = plt.figure(figsize=(720 / 72, 252 / 72))
    ax = fig.add_axes([0.085, 0.27, 0.905, 0.68])
    for x, (row, _, col) in enumerate(ROWS):
        v = float(data[row]["overall"])
        lo, hi = style.interval(data[row]["overall_ci"])
        ax.bar(x, v, 0.6, color=col, edgecolor=P["edge"], linewidth=0.8, zorder=3,
               hatch="////" if row == "7" else None, hatchcolor="#8a8a8a")
        ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", color=P["edge"], capsize=3, elinewidth=1, zorder=4)
        ax.text(x, hi + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=9.5)
    ax.set_xlim(-0.6, len(ROWS) - 0.4)
    ax.set_ylim(0, 1.25)
    ax.set_xticks(range(len(ROWS)), [r[1] for r in ROWS], fontsize=10.5)
    ax.tick_params(axis="x", length=0, pad=3)
    for t in ax.get_xticklabels():
        t.set_linespacing(1.05)
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylabel("Judge score (0–2)", fontsize=11.5)
    style.grid(ax)
    for name, a, b in GROUPS:
        ax.plot([a - 0.34, b + 0.34], [-0.25, -0.25], color=P["muted"], lw=0.8, transform=ax.get_xaxis_transform(),
                clip_on=False)
        ax.text((a + b) / 2, -0.3, name, ha="center", va="top", fontsize=10, color=P["muted"],
                transform=ax.get_xaxis_transform())
    style.save(fig, HERE, "axbench-min", tight=False)


if __name__ == "__main__":
    main()
