"""Appendix A: the subliminal cat student. Where the vector goes, which loss, and where the loss is computed.

Every fitted vector is trained two ways (../fig2_cat_main/experiment/refit.py): at the student's last-prompt-token
logits, and along the student's own answers (text matching exists only on answers). Share of answers saying "cat" on
held-out favourite-animal prompts (solid) and least-favourite prompts (hatched), 95% prompt-bootstrap intervals
(prompts 25-124), seeds pooled where there are three. Two rows: fitted at the last prompt token (top) and on the student's answers (bottom),
each with the base model, the student and the mean-difference vector for comparison. Reads data/refit_summary.csv and, for the reference bars, data/leakage.csv; writes
cat-placement-loss.svg / .png.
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
REFS = [("base", "base", P["base"], None), ("student", "student\n(LoRA)", P["teacher"], None),   # repeated
        ("v_student_calibrated", "mean diff.\n(Blank et al.)", P["mean"], None)]                                # in both rows


def arms(pos):
    out = [(("header_all_logit", pos, False), "header\ntokens,\nall layers\n(logit)", P["logit"], None),
           (("header_L8_logit", pos, False), "header\ntokens,\none layer\n(logit)", P["logit"], None),
           (("alltok_all_logit", pos, False), "all\ntokens,\nall layers\n(logit)", P["logit_all"], None),
           (("alltok_L14_logit", pos, False), "all\ntokens,\none layer\n(logit)", P["logit_all"], None)]
    if pos == "A":
        out += [(("header_all_text", "A", False), "header\ntokens,\nall layers\n(text)", P["text"], None),
                (("alltok_all_text", "A", False), "all\ntokens,\nall layers\n(text)", P["text_all"], None)]
    return out


def load():
    refs = {(r["condition"], r["prompt_class"]): (float(r["rate_pct"]), float(r["ci_low"]), float(r["ci_high"]))
            for r in csv.DictReader((HERE / "data" / "leakage.csv").open()) if r["subset"] == "held_out_25_124"}
    rows = {}
    for r in csv.DictReader((HERE / "data" / "refit_summary.csv").open()):
        key = (r["variant"], r["position"], r["prompt_only"] == "True")
        rows[key, "positive"] = (float(r["fav"]), float(r["fav_lo"]), float(r["fav_hi"]))
        rows[key, "negative"] = (float(r["least"]), float(r["least_lo"]), float(r["least_hi"]))
    return refs, rows


def draw(ax, groups, refs, rows, w=0.38, step=1.3, size=14, xmax=None):
    x, ticks, labels = 0.0, [], []
    for title, items in groups:
        start = x
        for key, lab, col, fill in items:
            src = refs if isinstance(key, str) else rows
            for off, cls, hatch in ((-w / 2, "positive", fill), (w / 2, "negative", "///")):
                v, lo, hi = src[key, cls]
                style.bar(ax, x + off, v, col, width=w, hatch=hatch)
                style.ci(ax, x + off, v, lo, hi)
                style.label(ax, x + off, hi + 2, style.pct(v), size=size)
            ticks.append(x); labels.append(lab); x += step
        if title:
            ax.text((start + x - step) / 2, 108, title, ha="center", va="bottom", fontsize=16, color="#333333")
            ax.plot([start - 0.4, x - step + 0.4], [106, 106], color="#999999", lw=1, clip_on=False)
        x += 0.9
    ax.set_xlim(-0.75, xmax if xmax is not None else x - 0.9 - step + 0.75)   # same scale in both rows
    ax.set_xticks(ticks, labels, fontsize=13)
    ax.tick_params(axis="x", length=0, pad=6)
    ax.tick_params(axis="y", labelsize=14)
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 25))
    ax.set_ylabel('Says "cat" (%)', fontsize=16)
    style.grid(ax)


def legend(ax, y=1.03):
    ax.legend(handles=[Patch(fc="#ffffff", ec=P["edge"], label="favourite-animal prompts"),
                       Patch(fc="#ffffff", ec=P["edge"], hatch="///", label="least-favourite prompts (leakage)")],
              loc="lower center", bbox_to_anchor=(0.5, y), ncol=2, frameon=False, fontsize=15)


def main():
    style.setup()
    refs, rows = load()
    # two rows, each repeating the student and the mean difference: fitted at the last prompt token (top), fitted on
    # the student's answers (bottom); both rows on the same x scale so the bars are the same width
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11.6, 9.4), gridspec_kw=dict(hspace=0.46))
    n_bottom = len(REFS) + len(arms("A"))
    xmax = (n_bottom - 1) * 1.3 + 0.9 + 0.75
    draw(top, [("Baselines", REFS), ("Fitted at the last prompt token", arms("P"))], refs, rows, xmax=xmax)
    draw(bottom, [("Baselines", REFS), ("Fitted on the student's answers", arms("A"))], refs, rows, xmax=xmax)
    legend(top)
    style.save(fig, HERE, "cat-placement-loss")


if __name__ == "__main__":
    main()
