"""Shared style for every blog figure (imported by figures/*/plot.py): palette (matching the blog's SVGs), fonts, and small helpers.

Colours: grey = reference model (teacher / student), lavender = mean-difference vector, orange = logit
matching, light blue = text matching, pale grey = base model, sage = other published vectors, red = dialled vector.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import logging  # noqa: E402

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

PALETTE = {
    "teacher": "#a6a6a6",      # reference model: prompted teacher, fine-tuned student
    "base": "#e3e3e3",
    "mean": "#cbbde6",         # mean-difference vectors
    "logit": "#f7c58b",        # logit matching, header
    "logit_all": "#d9893d",    # logit matching, every token (ablation)
    "text": "#c9d9ea",         # text matching
    "text_all": "#7fa3cc",     # text matching, every token (ablation)
    "other": "#d9e4d3",        # other published trained vectors (PrOSV, RePS)
    "lora": "#8a8a8a",
    "dial": "#e07468",         # logit matching + animal penalty
    "edge": "#444444",
    "ink": "#222222",
    "muted": "#555555",
    "grid": "#eeeeee",
}


def setup(**overrides):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 15, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": 14, "ytick.labelsize": 14,
        "legend.fontsize": 14, "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
        "savefig.facecolor": "#ffffff", "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": PALETTE["edge"], "axes.linewidth": 0.9, "text.color": PALETTE["ink"],
        "axes.labelcolor": PALETTE["ink"], "xtick.color": PALETTE["ink"], "ytick.color": PALETTE["muted"],
        "svg.fonttype": "none", "hatch.linewidth": 0.8,
        "svg.hashsalt": "logit-matching-blog",   # fixed element ids, so reruns give byte-identical SVGs
    })
    plt.rcParams.update(overrides)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=PALETTE["grid"], linewidth=1)
    ax.set_axisbelow(True)


def bar(ax, x, h, color, width=0.62, **kw):
    """A bar with a thin dark edge (so pale bars stay visible)."""
    return ax.bar(x, h, width=width, color=color, edgecolor=PALETTE["edge"], linewidth=0.9, zorder=3, **kw)


def ci(ax, x, v, lo, hi):
    ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", color=PALETTE["edge"], capsize=4, elinewidth=1.3, zorder=4)


def label(ax, x, y, text, size=14, **kw):
    ax.text(x, y, text, ha="center", va="bottom", fontsize=size, color=PALETTE["ink"], **kw)


def fmt(v):
    return f"{v:.0f}" if abs(v - round(v)) < 0.05 or v >= 10 else f"{v:.1f}"


def pct(v):
    """Bar label for a percentage: whole numbers, one decimal below 1."""
    return f"{v:.0f}" if v >= 1 or v == 0 else f"{v:.1f}"


def interval(s):
    return [float(x) for x in json.loads(s)]


def save(fig, here, name, tight=True):
    """Write <name>.svg (the file the blog uses) and <name>.png. tight=False keeps the exact figure size."""
    here = Path(here)
    bbox = "tight" if tight else None
    fig.savefig(here / f"{name}.svg", bbox_inches=bbox, metadata={"Date": None})
    fig.savefig(here / f"{name}.png", dpi=200, bbox_inches=bbox, metadata={"Software": None})
    plt.close(fig)
    print(here / f"{name}.svg")
