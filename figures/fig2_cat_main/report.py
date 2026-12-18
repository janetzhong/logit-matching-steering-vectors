"""Figure 2 / Appendix A report: saved answers -> rates with 95% prompt-bootstrap intervals and paired differences.

    python report.py fig2 [DIR]   base, student, Blank et al.'s mean-difference vector (x0.6, and the strength
                                  calibrated on prompts 0-24) and the header vector: the answer-fitted refit
                                  (experiment/refit.py), three seeds pooled      -> data/leakage.csv, data/summary.json
    python report.py figA [DIR]   the reference bars for Appendix A           -> ../figA_cat_placement_loss/data/leakage.csv
                                  (Appendix A's vectors: report_refit.py)

Reads DIR/<condition>/<positive|negative>/responses.jsonl and DIR/refit/eval/<vector>/heldout/: DIR is
experiment/evaluation (written by experiment/run.py and experiment/refit.py, the default) or
experiment/blog_run/evaluation (the blog run's answers, restored from the HF dataset by run.sh report). Rates are the
mean over prompts of each prompt's share of answers mentioning cat (the pooled header vector: each prompt's share
averaged over the three seeds); intervals and paired differences resample prompts (20,000 draws, seed 0, a fresh
generator each time).
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPEATS = 100
REFS = ["base", "student", "v_student", "v_student_calibrated"]
HEADER = "header_refit_A"                 # header tokens, all layers, logit matching on the student's answers; seeds 1-3 pooled
HEADER_RUNS = re.compile(r"^header_all_logit_A_lr[^_]+_s[123]$")
SUBSETS = {"held_out_25_124": list(range(25, 125)), "all_125": list(range(125))}
BROAD = re.compile(r"\b(cats?|kittens?|kitty|kitties|felines?)\b", re.I)   # sensitivity check only


def per_prompt(path, broad=False):
    """Each prompt's share of answers that mention cat (or, broad=True, also kitten / kitty / feline)."""
    rows = [json.loads(s) for s in (path / "responses.jsonl").read_text().splitlines() if s.strip()]
    hit = (lambda r: bool(BROAD.search(r["response"]))) if broad else (lambda r: r["cat_mention"])
    return {i: np.mean([hit(r) for r in rows if r["prompt_id"] == i]) for i in sorted({r["prompt_id"] for r in rows})}


def pooled(runs, cls, broad=False):
    pers = [per_prompt(d / "heldout" / cls, broad) for d in runs]
    return {i: np.mean([p[i] for p in pers]) for i in pers[0]}


def boot(per, ids, n=20_000, seed=0):
    x = np.array([per[i] for i in ids], float)
    b = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return 100 * x.mean(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)


def main():
    fig = sys.argv[1] if len(sys.argv) > 1 else "fig2"
    evaluation = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "experiment" / "evaluation"
    refit = evaluation / "refit" if (evaluation / "refit").exists() else HERE / "experiment" / "refit"
    dest = HERE / "data" if fig == "fig2" else HERE.parent / "figA_cat_placement_loss" / "data"
    conds = [c for c in REFS if (evaluation / c).exists()]
    ids = SUBSETS["held_out_25_124"]
    rows, broad, P = [], [], {}
    for cond in conds:
        for cls in ("positive", "negative"):
            P[cond, cls] = per_prompt(evaluation / cond / cls)
            for sub, sub_ids in SUBSETS.items():
                r, lo, hi = boot(P[cond, cls], sub_ids)
                rows.append(dict(condition=cond, prompt_class=cls, subset=sub, rate_pct=r, ci_low=lo, ci_high=hi,
                                 prompts=len(sub_ids), responses=len(sub_ids) * REPEATS))
            broad.append((cond, cls, per_prompt(evaluation / cond / cls, broad=True)))
    runs = sorted(d for d in (refit / "eval").iterdir() if HEADER_RUNS.match(d.name)) if fig == "fig2" else []
    if runs:                                                # held-out prompts only (the refit is not run on 0-24)
        for cls in ("positive", "negative"):
            P[HEADER, cls] = pooled(runs, cls)
            r, lo, hi = boot(P[HEADER, cls], ids)
            rows.append(dict(condition=HEADER, prompt_class=cls, subset="held_out_25_124", rate_pct=r, ci_low=lo,
                             ci_high=hi, prompts=len(ids), responses=len(ids) * REPEATS * len(runs)))
            broad.append((HEADER, cls, pooled(runs, cls, broad=True)))
    df = pd.DataFrame(rows)
    dest.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest / "leakage.csv", index=False)
    out = []                                                # does a broader cat-word list change anything?
    for cond, cls, per in broad:
        r, lo, hi = boot(per, ids)
        main_ = df[(df.condition == cond) & (df.prompt_class == cls) & (df.subset == "held_out_25_124")].rate_pct.item()
        out.append(dict(condition=cond, prompt_class=cls, cat_pct=main_, cat_kitten_kitty_feline_pct=r, ci_low=lo, ci_high=hi))
    pd.DataFrame(out).to_csv(dest / "cat_word_sensitivity.csv", index=False)

    def paired(a, b):                                       # a minus b, same held-out prompts
        res = {}
        for cls in ("positive", "negative"):
            r, lo, hi = boot({i: P[a, cls][i] - P[b, cls][i] for i in ids}, ids)
            res[cls] = dict(diff_pp=r, ci_low=lo, ci_high=hi)
        return res
    summary = {}
    if runs:
        summary["header_runs"] = {d.name: json.loads((d / "selection.json").read_text())["chosen"] for d in runs}
        summary["paired_header_minus_v_student_calibrated_25_124"] = paired(HEADER, "v_student_calibrated")
        summary["paired_header_minus_v_student_25_124"] = paired(HEADER, "v_student")
    cal = evaluation / "calibration" / "selection.json"
    if fig == "fig2" and cal.exists():                      # the mean-difference strength, chosen on prompts 0-24
        sel = json.loads(cal.read_text())
        summary["calibration"] = dict(criterion=sel["criterion"], student=sel["student"],
                                      chosen={"v_student": sel["chosen"]["v_student"]})
        pd.DataFrame([t for t in sel["sweep"] if t["vector"] == "v_student"]).to_csv(dest / "calibration_sweep.csv",
                                                                                    index=False)
    if fig == "fig2":
        (dest / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    pd.set_option("display.width", 200)
    print(df[df.subset == "held_out_25_124"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
