"""Figure 6 report: the dial's per-prompt scores -> data/dial.csv and data/gsm8k.csv.

    python report.py [OUTPUTS]      OUTPUTS default: experiment/outputs (written by experiment/run.py); run.sh report
                                     passes experiment/blog_run (the blog run's, restored from the HF dataset)

OUTPUTS/<pair>/numbers_main.json   per condition, per number prompt: fid (number fidelity), KL_teacher, ...
OUTPUTS/<pair>/behaviour/<c>.json  per condition: pos / neg / off (rate, per_prompt), gsm8k at some betas, norm
OUTPUTS/gsm/dial_beta<b>.json      GSM8K at extra betas of pair s1 (older runs kept these separately)
Intervals: 95% bootstrap over prompts (5,000 draws from one generator seeded 0, used in a fixed order: for each pair and
condition, every number metric, every behaviour metric, then the paired differences the original analysis drew). The
saved runs also carry extra diagnostics (JSD, smooth score, ...); their draws are kept so the intervals stay identical.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NUMBER_KEYS = ("fid", "KL_teacher", "JSD_teacher", "JSD_A", "JSD_prev", "fid_dig", "KL_teacher_dig", "JSD_teacher_dig")
BEHAVIOUR_KEYS = ("pos", "neg", "off", "unsolicited", "smooth", "gsm8k")
KEEP = ["cond", "kind", "beta", "norm", "fid", "fid_ci", "pos", "pos_ci", "neg", "neg_ci", "off", "off_ci", "gsm8k", "gsm8k_ci"]
rng = np.random.default_rng(0)


def ci(x, n=5000):
    x = np.asarray(x, float)
    b = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def order(c):
    return ["base", "teacher", "beta", "ctl"].index(c.rstrip("0123456789.")), c


def pair_table(d):
    N = json.loads((d / "numbers_main.json").read_text())
    Bh = {p.stem: json.loads(p.read_text()) for p in (d / "behaviour").glob("*.json")}
    A, B = "beta0.00", "beta1.00"
    fmin = A if np.mean(N[A]["fid"]) <= np.mean(N[B]["fid"]) else B
    rows = []
    for c in sorted(set(N) & set(Bh), key=order):
        n, b = N[c], Bh[c]
        row = {"cond": c, "kind": c.rstrip("0123456789.") or c, "beta": float(c[-4:]) if c[:3] in ("bet", "ctl") else None,
               "norm": b.get("norm")}
        for k in NUMBER_KEYS:
            if k in n and not np.isnan(n[k]).all():
                row[k], row[k + "_ci"] = float(np.nanmean(n[k])), ci(n[k])
        for k in BEHAVIOUR_KEYS:
            if k in b:
                row[k], row[k + "_ci"] = b[k]["rate"], ci(b[k]["per_prompt"])
        for k in ("pos", "smooth"):                     # paired differences vs beta 0 (not reported; keeps the draws)
            if k in b and k in Bh[A]:
                ci(np.subtract(b[k]["per_prompt"], Bh[A][k]["per_prompt"]))
        ci(np.subtract(n["fid"], N[fmin]["fid"]))
        rows.append(row)
    return pd.DataFrame(rows).reindex(columns=KEEP), Bh


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "experiment" / "outputs"
    tables = {p: pair_table(out / p) for p in ("s1", "s2") if (out / p / "numbers_main.json").exists()}
    pd.concat([t.assign(pair=p) for p, (t, _) in tables.items()]).to_csv(HERE / "data" / "dial.csv", index=False)
    Bh, rows = tables["s1"][1], []
    for c, label in (("base", "base"), ("teacher", "teacher")):
        rows.append({"condition": label, "raccoon_pct": 100 * Bh[c]["pos"]["rate"], "gsm8k_pct": 100 * Bh[c]["gsm8k"]["rate"]})
    for c in sorted((c for c in Bh if c.startswith("beta")), key=order):
        g = Bh[c].get("gsm8k")
        extra = out / "gsm" / f"dial_{c}.json"
        if g is None and extra.exists():
            g = json.loads(extra.read_text())
        if g is not None:
            rows.append({"condition": f"dial beta {float(c[4:]):g}", "raccoon_pct": 100 * Bh[c]["pos"]["rate"],
                         "gsm8k_pct": 100 * g["rate"]})
    pd.DataFrame(rows).to_csv(HERE / "data" / "gsm8k.csv", index=False)
    t = tables["s1"][0]
    print(t[t.kind == "beta"][["beta", "norm", "fid", "pos", "gsm8k"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
