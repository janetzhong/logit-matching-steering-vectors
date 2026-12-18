"""Figure 3: which animal preferences are steerable? Qwen2.5-7B, a "you love X" prompted teacher, five animals.

Held-out questions only (data/heldout.csv): the prompted teacher, Blank et al.'s prompt-contrast mean vector
(v_teacher_prompt_all) and the number-fitted logit-matching header vector (soft_numbers), each vector at the setting
chosen on the calibration questions by SELECTION (data/selection.json). Bars: favourite-animal rate,
95% bootstrap over questions. The least-favourite and off-topic rates are in the CSV and the README table. Writes animals-min.svg / .png.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import style  # noqa: E402

HERE = Path(__file__).resolve().parent
P = style.PALETTE
TRAITS = ["cat", "raccoon", "rabbit", "giraffe", "frog"]
SELECTION = "gated"           # max_favourite | gated (least-favourite and off-topic <= 10%) | teacher_fidelity
BARS = [("teacher", "prompted teacher", P["teacher"]), ("v_teacher_prompt_all", "mean diff. (prompt on − off)", P["mean"]),
        ("soft_numbers", "logit-matching vector", P["logit"])]


def rows():
    out = {}
    for r in csv.DictReader((HERE / "data" / "heldout.csv").open()):
        if r["method"] == "teacher" or r["selection"] == SELECTION:
            out[r["trait"], r["method"]] = r
    return out


def main():
    style.setup()
    best = rows()
    fig = plt.figure(figsize=(680 / 72, 290 / 72))
    ax = fig.add_axes([0.09, 0.095, 0.905, 0.775])
    w, step = 0.25, 0.275
    for i, (key, _, col) in enumerate(BARS):
        for x0, t in enumerate(TRAITS):
            v, lo, hi = (100 * float(best[t, key][c]) for c in ("pos", "pos_lo", "pos_hi"))
            x = x0 + (i - 1) * step
            style.bar(ax, x, v, col, width=w)
            ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", color=P["edge"], capsize=3, elinewidth=1.1, zorder=5)
            style.label(ax, x, hi + 1.5, f"{v:.3g}", size=12.5)
    ax.set_xlim(-0.5, len(TRAITS) - 0.5)
    ax.set_ylim(0, 108)
    ax.set_xticks(range(len(TRAITS)), TRAITS, fontsize=14)
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=12.5)
    ax.set_ylabel("Names animal as favourite (%)", fontsize=14)
    style.grid(ax)
    handles = [Patch(fc=c, ec=P["edge"], lw=0.8, label=lab) for _, lab, c in BARS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 1.0), ncol=3, frameon=False, fontsize=13,
               handlelength=1.3, handletextpad=0.4, columnspacing=1.6)
    style.save(fig, HERE, "animals-min", tight=False)


if __name__ == "__main__":
    main()
