"""Appendix B: AxBench overall score (harmonic mean of concept, instruction and fluency judge scores, 0-2) on 30
held-out concepts, Gemma-2-2B-it. Error bars: 95% bootstrap intervals over concepts. Reads data/test_scores.csv
(rows: 1 logit header, A1 logit all tokens, 3 text header, A3 text all tokens, 4 PrOSV, 5 RePS, 6b prompt-contrast
mean, 9 base, 8 prompt, 7 prompt x3); writes axbench-min.svg / .png. Rows 2 (soft-label) and 6 (answer-contrast mean)
are in the table but not in the figure.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt  # noqa: E402

import style  # noqa: E402

HERE = Path(__file__).resolve().parent
P = style.PALETTE
ROWS = [("1", "logit\nheader\nvector", P["logit"], None), ("A1", "logit\nall-token\nvector", P["logit_all"], None),
        ("3", "text\nheader\nvector\n(PrOSV-like)", P["text"], None), ("A3", "text\nall-token\nvector", P["text_all"], None),
        ("4", "PrOSV", P["other"], None), ("5", "RePS", P["other"], None), ("6b", "mean\ndiff.", P["mean"], None),
        ("9", "base", P["base"], None), ("8", "prompt", P["teacher"], None), ("7", "prompt\n×3 ampl.", "#7a7a7a", None)]


def main():
    style.setup(**{"hatch.linewidth": 0.6})
    data = {r["row"]: r for r in csv.DictReader((HERE / "data" / "test_scores.csv").open())}
    fig = plt.figure(figsize=(720 / 72, 270 / 72))
    ax = fig.add_axes([0.075, 0.25, 0.915, 0.71])
    for x, (row, _, col, hatch) in enumerate(ROWS):
        v = float(data[row]["overall"])
        lo, hi = style.interval(data[row]["overall_ci"])
        ax.bar(x, v, 0.64, color=col, edgecolor=P["edge"], linewidth=0.8, zorder=3, hatch=hatch, hatchcolor=P["edge"])
        ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", color=P["edge"], capsize=3.5, elinewidth=1, zorder=4)
        ax.text(x, hi + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=11)
    ax.set_xlim(-0.6, len(ROWS) - 0.4)
    ax.set_ylim(0, 1.25)
    ax.set_xticks(range(len(ROWS)), [r[1] for r in ROWS], fontsize=11)
    ax.tick_params(axis="x", length=0, pad=4)
    for t in ax.get_xticklabels():
        t.set_linespacing(1.05)
    ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylabel("AxBench score (0–2)", fontsize=11.5)
    style.grid(ax)
    style.save(fig, HERE, "axbench-min", tight=False)


if __name__ == "__main__":
    main()
