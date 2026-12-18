"""Figure 4: raccoon preference by loss (a), soft-label temperature (b) and which logits are matched (c), Qwen2.5-7B.

Bars: mean over five seeds (data order on a fixed dataset); error bars: lowest to highest seed. Reads
data/figure_data.json; writes loss-temperature-min.svg / .png.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import style  # noqa: E402

HERE = Path(__file__).resolve().parent
P = style.PALETTE
PANELS = [  # (title, [(x label, arm or reference, colour, hatch)])
    ("(a) logit vs text matching", [("base", "base", P["base"], None), ("teacher", "teacher", P["teacher"], None),
                            ("logit\nmatching", "logit", P["logit"], None), ("text\nmatching", "text", P["text"], None)]),
    ("(b) soft-label loss", [("T = 1", "kl_T1", "#fdf3e8", None), ("T = 2", "kl_T2", "#fcead6", None), ("T = 2.2", "kl_T2.2", "#fbe2c5", None), ("T = 4", "kl_T4", "#fadab4", None), ("T = 16", "kl_T16", "#f9d1a2", None),
                                             ("logit\nmatching", "logit", P["logit"], None)]),
    ("(c) masking logits", [("all logits\n(no mask)", "logit", P["logit"], None),
                                      ("animal\nlogits\nonly", "logit_animal", P["logit"], "..."),
                                      ("number\nlogits\nonly", "logit_num", P["logit"], "...")]),
]


def main():
    style.setup(**{"font.size": 13, "axes.linewidth": 0.8})
    d = json.loads((HERE / "data" / "figure_data.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(12.9, 4.6), sharey=True,
                             gridspec_kw={"width_ratios": [5.1, 6.4, 3.7], "wspace": 0.08})
    for ax, (title, bars) in zip(axes, PANELS):
        for x, (_, key, col, hatch) in enumerate(bars):
            if key in d["references"]:
                v, top = 100 * d["references"][key]["pos"], None
            else:
                pts = 100 * np.array(list(d["arms"][key]["per_seed_pos"].values()))
                v, top = pts.mean(), pts.max()
                ax.errorbar(x, v, yerr=[[v - pts.min()], [top - v]], fmt="none", color=P["edge"], capsize=3,
                            elinewidth=1, zorder=3)
            ax.bar(x, v, 0.62, color=col, edgecolor=P["edge"], linewidth=0.9, zorder=2, hatch=hatch, hatchcolor=P["edge"])
            top = v if top is None else top
            ax.text(x, max(top + 2, 102) if top > 90 else top + 2,   # clear of the teacher line
                    style.pct(v), ha="center", va="bottom", fontsize=13, zorder=5,
                    bbox=dict(boxstyle="square,pad=0.08", fc="#ffffff", ec="none"))
        ax.set_xticks(range(len(bars)), [b[0] for b in bars], fontsize=13)
        ax.tick_params(axis="x", length=0, pad=4)
        ax.set_title(title, loc="left", fontsize=14, pad=10)
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 25, 50, 75, 100])
        style.grid(ax)
    axes[0].set_ylabel("Says raccoon (%)", fontsize=14)
    axes[0].tick_params(axis="y", labelsize=12.5)
    for a in axes[1:]:
        a.axhline(100, color=P["muted"], lw=0.9, ls=(0, (4, 3)), zorder=1)
    axes[2].text(len(PANELS[2][1]) - 0.42, 100, "teacher", va="center", ha="left", fontsize=12, color=P["muted"])
    style.save(fig, HERE, "loss-temperature-min")


if __name__ == "__main__":
    main()
