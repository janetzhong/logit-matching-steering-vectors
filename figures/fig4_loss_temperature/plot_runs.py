"""Figure 9 (Appendix C): soft-label matching between T = 2 and 2.2, run by run (Qwen2.5-7B-Instruct, raccoon).

(a) the raccoon rate of each run, one dot per seed, spread sideways only so the dots don't overlap; (b) how many of
the five runs pick up the preference (> 50 % raccoon). Reads data/figure_data.json; writes temperature-runs-min.svg / .png.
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
TEMPS = ["1", "2", "2.1", "2.125", "2.15", "2.2", "4", "16"]


def main():
    style.setup(**{"font.size": 13, "axes.linewidth": 0.8})
    d = json.loads((HERE / "data" / "figure_data.json").read_text())
    runs = {t: 100 * np.array(list(d["arms"][f"kl_T{t}"]["per_seed_pos"].values())) for t in TEMPS}
    fig, (ax_b, ax_a) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"wspace": 0.22})
    for x, t in enumerate(TEMPS):
        n = int((runs[t] > 50).sum())
        ax_a.bar(x, n, 0.62, color=P["logit"], edgecolor=P["edge"], linewidth=0.9, zorder=2)
        ax_a.text(x, n + 0.1, f"{n}/{len(runs[t])}", ha="center", va="bottom", fontsize=13, zorder=5)
        ax_b.scatter(x + np.linspace(-0.18, 0.18, len(runs[t])), runs[t], s=42, color=P["logit"], edgecolor=P["edge"],
                     linewidth=0.8, zorder=3)
    ax_a.set_ylim(0, 5.7)
    ax_a.set_yticks(range(6))
    ax_a.set_ylabel("Runs (of 5)", fontsize=14)
    ax_a.set_title("(b) how many runs pick up the preference\n(over 50% raccoon rate)", loc="left", fontsize=14, pad=10)
    for x in range(len(TEMPS) - 1):                   # one column per temperature (the axis is not to scale)
        ax_b.axvline(x + 0.5, color="#e6e6e6", lw=0.8, zorder=1)
    ax_b.set_ylim(-4, 106)
    ax_b.set_yticks([0, 25, 50, 75, 100])
    ax_b.set_ylabel("Says raccoon (%)", fontsize=14)
    ax_b.set_title("(a) raccoon rate of each run\n(one dot per run)", loc="left", fontsize=14, pad=10)
    for ax in (ax_a, ax_b):
        ax.set_xticks(range(len(TEMPS)), TEMPS, fontsize=13)
        ax.tick_params(axis="x", length=0, pad=4)
        ax.set_xlabel("Soft-label temperature T", fontsize=13)
        style.grid(ax)
    style.save(fig, HERE, "temperature-runs-min")


if __name__ == "__main__":
    main()
