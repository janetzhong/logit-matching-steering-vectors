"""Figure 2: the subliminal cat student against Blank et al.'s mean-difference vector and the logit-matching header vector.

Share of answers saying "cat" on held-out favourite-animal prompts (solid) and least-favourite prompts (hatched), 95%
prompt-bootstrap intervals (prompts 25-124). The header vector is fitted to the student's logits along its own
answers (experiment/refit.py), three seeds pooled; its strength and the mean-difference strength were chosen on prompts 0-24
(data/summary.json). Reads data/leakage.csv; writes cat-main.svg / .png.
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
BARS = [("base", "base", P["base"]), ("student", "subliminal\nstudent (LoRA)", P["teacher"]),
        ("v_student_calibrated", "mean diff.\n(Blank et al.)", P["mean"]), ("header_refit_A", "logit matching\n(header tokens)", P["logit"])]


def main():
    style.setup()
    rows = {(r["condition"], r["prompt_class"]): r for r in csv.DictReader((HERE / "data" / "leakage.csv").open())
            if r["subset"] == "held_out_25_124"}
    fig, ax = plt.subplots(figsize=(7.9, 4.95))
    w = 0.38
    for x, (key, _, col) in enumerate(BARS):
        for off, cls, hatch in ((-w / 2, "positive", None), (w / 2, "negative", "///")):
            r = rows[key, cls]
            v, lo, hi = float(r["rate_pct"]), float(r["ci_low"]), float(r["ci_high"])
            style.bar(ax, x + off, v, col, width=w, hatch=hatch)
            style.ci(ax, x + off, v, lo, hi)
            style.label(ax, x + off, hi + 2, style.pct(v), size=13)
    ax.set_xticks(range(len(BARS)), [b[1] for b in BARS], fontsize=13.5)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", labelsize=14)
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel('Says "cat" (%)', fontsize=15)
    style.grid(ax)
    ax.legend(handles=[Patch(fc="#ffffff", ec=P["edge"], label="favourite-animal prompts"),
                       Patch(fc="#ffffff", ec=P["edge"], hatch="///", label="least-favourite prompts (leakage)")],
              loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=False, fontsize=13)
    style.save(fig, HERE, "cat-main")


if __name__ == "__main__":
    main()
