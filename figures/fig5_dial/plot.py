"""Figure 6: a dial for one trait (raccoon teacher, Qwen2.5-7B, seed 1).

Left: the two vectors at the ends of the dial, with the base model and the teacher: number fit (share of the teacher's
logit change on number tokens recovered) and raccoon answers. Right: interpolating between them, v = A + beta (B - A) for beta = 0 ... 1
(A = logit matching, B = logit matching + animal penalty): number fit, raccoon answers and GSM8K (100 problems).
Error bars and grey bands: 95% bootstrap intervals over prompts (over problems for GSM8K). GSM8K at beta 0.7 and 0.9 has
no stored interval, so it is bootstrapped here from the count correct (5,000 draws, as in report.py), which reproduces
the stored ones to within a point. Reads data/dial.csv (pair s1) and data/gsm8k.csv; writes dial-min.svg / .png.
"""
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import style  # noqa: E402

HERE = Path(__file__).resolve().parent
P = style.PALETTE
POINT = LinearSegmentedColormap.from_list("point", [P["logit"], P["dial"]])   # marker fill, beta 0 -> 1
LINE = LinearSegmentedColormap.from_list("line", ["#f0a150", "#b82f2a"])    # line segments, a darker version


def num(v):
    """One decimal, without a trailing .0 (91.2, 98, 0.5)."""
    return f"{v:.1f}".removesuffix(".0")


def count_ci(pct, n=100, draws=5000):
    """95% bootstrap interval of a rate from n yes/no outcomes, in percent (depends only on the count)."""
    k = round(pct * n / 100)
    x = np.r_[np.ones(k), np.zeros(n - k)]
    m = x[np.random.default_rng(0).integers(0, n, (draws, n))].mean(1)
    return 100 * np.percentile(m, 2.5), 100 * np.percentile(m, 97.5)


def load():
    rows = [r for r in csv.DictReader((HERE / "data" / "dial.csv").open()) if r["pair"] == "s1"]
    ref = {r["kind"]: r for r in rows if r["kind"] in ("base", "teacher")}
    dial = sorted((r for r in rows if r["kind"] == "beta"), key=lambda r: float(r["beta"]))
    gsm = list(csv.DictReader((HERE / "data" / "gsm8k.csv").open()))
    return ref, dial, gsm


def line_panel(ax, x, y, ylab, labels):
    for k in range(len(x) - 1):
        ax.plot(x[k:k + 2], y[k:k + 2], color=LINE((x[k] + x[k + 1]) / 2), lw=1.8, zorder=3)
    ax.scatter(x, y, c=[POINT(b) for b in x], edgecolor=P["edge"], linewidths=0.8, s=22, zorder=4)
    for i, dy in labels:   # (point index, offset in data units); end labels lean inwards
        ha = {0: "left", len(x) - 1: "right"}.get(i % len(x), "center")
        ax.text(x[i] + {"left": -0.01, "right": 0.01, "center": 0}[ha], y[i] + dy, num(y[i]), ha=ha, va="center",
                fontsize=9.5)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 50, 100])
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylabel(ylab, fontsize=10.5)
    style.grid(ax)


def main():
    style.setup()
    ref, dial, gsm = load()
    H, BOT, AXH, GAP = 374, 80, 250, 22   # px: figure height, bottom margin, height of both panels, gap on the right
    fig = plt.figure(figsize=(680 / 72, H / 72))

    # left: base, teacher and the two ends of the dial
    ax = fig.add_axes([0.085, BOT / H, 0.382, AXH / H])
    bars = [("Base model", ref["base"], P["base"]), ("Teacher", ref["teacher"], P["teacher"]),
            ("Logit matching", dial[0], P["logit"]), ("Logit matching + animal penalty", dial[-1], P["dial"])]
    for g, key in enumerate(("fid", "pos")):
        for i, (_, r, col) in enumerate(bars):
            v = max(0.0, 100 * float(r[key]))
            x = g + (i - 1.5) * 0.21
            ax.bar(x, v, 0.19, color=col, edgecolor=P["edge"], linewidth=0.8, zorder=3)
            lo, hi = (max(0.0, 100 * c) for c in style.interval(r[key + "_ci"]))
            if hi - lo > 0.05:   # base and teacher are fixed by definition
                ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", color=P["edge"], capsize=2.5, elinewidth=1,
                            zorder=4)
            ax.text(x, max(v, hi) + 1.5, num(v), ha="center", va="bottom", fontsize=9.5)
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(0, 100)
    ax.set_xticks([g + (i - 1.5) * 0.21 for g in (0, 1) for i in range(4)],
                  ["base model", "teacher", "logit matching vector", "animal penalty vector"] * 2, fontsize=9.5, rotation=40, ha="right",
                  rotation_mode="anchor")
    ax.text(0, 111, "Number fit", ha="center", fontsize=11.5)
    ax.text(1, 111, "Says raccoon", ha="center", fontsize=11.5)
    ax.tick_params(axis="x", length=0)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=10.5)
    ax.set_ylabel("Percent (%)", fontsize=11.5)
    style.grid(ax)

    # right: the dial
    beta = np.array([float(r["beta"]) for r in dial])
    fid = np.array([100 * float(r["fid"]) for r in dial])
    pos = np.array([100 * float(r["pos"]) for r in dial])
    lo, hi = (100 * np.array([style.interval(r["pos_ci"]) for r in dial])).T
    flo, fhi = (100 * np.array([style.interval(r["fid_ci"]) for r in dial])).T
    stored = {float(r["beta"]): style.interval(r["gsm8k_ci"]) for r in dial if r["gsm8k_ci"]}
    gbase = float(next(r for r in gsm if r["condition"] == "base")["gsm8k_pct"])
    gpts = sorted((float(r["condition"].split("beta ")[1].split(" ")[0]), float(r["gsm8k_pct"]))
                  for r in gsm if r["condition"].startswith("dial beta"))
    gx, gy = np.array([b for b, _ in gpts]), np.array([v for _, v in gpts])
    glo, ghi = np.array([[100 * c for c in stored[b]] if b in stored else count_ci(v) for b, v in gpts]).T
    h = (AXH - 2 * GAP) / 3
    a1, a2, a3 = (fig.add_axes([0.6012, (BOT + k * (h + GAP)) / H, 0.3638, h / H]) for k in (2, 1, 0))
    a1.fill_between(beta, flo, fhi, color="#ececec", lw=0, zorder=1)
    line_panel(a1, beta, fid, "Number fit (%)", [(0, -14), (-1, -14)])
    a2.fill_between(beta, lo, hi, color="#ececec", lw=0, zorder=1)
    line_panel(a2, beta, pos, "Says raccoon (%)", [(0, -16), (-1, 14)])
    a3.axhline(gbase, color="#777777", lw=1.2, ls=(0, (4, 3)), zorder=2)
    a3.annotate(f"base model: {gbase:.0f}", xy=(0.27, gbase + 1.5), xytext=(0.36, gbase + 19), ha="left", va="center",
                fontsize=9.5, color=P["muted"], annotation_clip=False,
                arrowprops=dict(arrowstyle="-|>", color="#777777", lw=0.9, mutation_scale=7,
                                shrinkA=1, shrinkB=0, connectionstyle="arc3,rad=0.25"))
    a3.errorbar(gx, gy, yerr=[gy - glo, ghi - gy], fmt="none", color=P["edge"], capsize=2, elinewidth=0.9, zorder=2)
    line_panel(a3, gx, gy, "GSM8K (%)", [(0, -24), (1, -24), (-1, -24)])
    for a in (a1, a2):
        a.tick_params(axis="x", labelbottom=False)
    a3.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1], ["0", ".2", ".4", ".6", ".8", "1"], fontsize=11)
    a3.text(0, -0.34, "logit matching vector", transform=a3.get_xaxis_transform(), ha="left", va="top", fontsize=9.5,
            color=P["muted"])
    a3.text(1, -0.34, "animal penalty vector", transform=a3.get_xaxis_transform(), ha="right", va="top", fontsize=9.5,
            color=P["muted"])
    a3.set_xlabel("Interpolation between the two vectors", fontsize=11.5, labelpad=21)
    fig.align_ylabels([a1, a2, a3])
    style.save(fig, HERE, "dial-min", tight=False)


if __name__ == "__main__":
    main()
