"""Experiment 1 refit report: every fitted cat vector, fitted at the prompt (P) or on the student's answers (A).

    python report_refit.py [REFIT_DIR]     default experiment/refit (written by experiment/refit.py)

Writes ../figA_cat_placement_loss/data/:
  refit_runs.csv      one row per vector (and per "prompt only" evaluation): learning rate, fit length, best step,
                      whether the fit plateaued, chosen strength, held-out favourite / least-favourite rates with 95%
                      prompt-bootstrap intervals, the cat/kitten/kitty/feline rescore, GSM8K
  refit_summary.csv   one row per variant x position: seeds pooled (each prompt's rate averaged over seeds, then the
                      same bootstrap), plus the per-seed range
  refit_lr.csv        the learning-rate choice: each candidate's best held-out fit loss on seed 1
Held-out prompts 25-124, 100 answers each; 20,000 bootstrap draws, seed 0.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TEST = list(range(25, 125))
BROAD = re.compile(r"\b(cats?|kittens?|kitty|kitties|felines?)\b", re.I)
NAME = re.compile(r"^(?P<variant>.+?)_(?P<pos>[PA])_lr(?P<lr>[^_]+)_s(?P<seed>\d+)$")


def per_prompt(path, broad=False):
    rows = [json.loads(s) for s in (path / "responses.jsonl").read_text().splitlines() if s.strip()]
    hit = (lambda r: bool(BROAD.search(r["response"]))) if broad else (lambda r: r["cat_mention"])
    return {i: np.mean([hit(r) for r in rows if r["prompt_id"] == i]) for i in sorted({r["prompt_id"] for r in rows})}


def boot(per, n=20_000, seed=0):
    x = np.array([per[i] for i in TEST], float)
    b = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return 100 * x.mean(), 100 * np.percentile(b, 2.5), 100 * np.percentile(b, 97.5)


def main():
    refit = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "experiment" / "refit"
    dest = HERE.parent / "figA_cat_placement_loss" / "data"
    chosen = json.loads((refit / "fits" / "chosen.json").read_text())
    runs, pooled = [], {}
    for d in sorted((refit / "eval").iterdir()):
        cond = d.name
        prompt_only = cond.endswith("_prompt")
        m = NAME.match(cond[:-len("_prompt")] if prompt_only else cond)
        if not m or not (d / "heldout/negative/complete.json").exists():
            continue
        fitinfo = json.loads((refit / "fits" / f"{m.group(0)}.json").read_text())
        sel = json.loads((d / "selection.json").read_text())
        gsm = json.loads((d / "gsm8k.json").read_text())["rate"] if (d / "gsm8k.json").exists() else None
        row = dict(variant=m["variant"], position=m["pos"], prompt_only=prompt_only, seed=int(m["seed"]),
                   lr=float(m["lr"]), cap=fitinfo["cap"], best_step=fitinfo["best_step"],
                   plateaued=fitinfo["plateaued"], best_val=fitinfo["best_val"], scale=sel["chosen"], gsm8k=gsm)
        for cls, key in (("positive", "fav"), ("negative", "least")):
            per = per_prompt(d / "heldout" / cls)
            row[key], row[key + "_lo"], row[key + "_hi"] = boot(per)
            row[key + "_broad"] = boot(per_prompt(d / "heldout" / cls, broad=True))[0]
            pooled.setdefault((m["variant"], m["pos"], prompt_only, cls), []).append(per)
        runs.append(row)
    runs = pd.DataFrame(runs).sort_values(["variant", "position", "prompt_only", "seed"])
    summary = []
    for (variant, pos, po), g in runs.groupby(["variant", "position", "prompt_only"]):
        row = dict(variant=variant, position=pos, prompt_only=po, seeds=len(g), lr=g.lr.iloc[0],
                   scales=",".join(f"{s:g}" for s in g.scale), all_plateaued=bool(g.plateaued.all()))
        for cls, key in (("positive", "fav"), ("negative", "least")):
            pers = pooled[variant, pos, po, cls]
            row[key], row[key + "_lo"], row[key + "_hi"] = boot({i: np.mean([p[i] for p in pers]) for i in TEST})
            row[key + "_min"], row[key + "_max"] = g[key].min(), g[key].max()
        summary.append(row)
    dest.mkdir(parents=True, exist_ok=True)
    runs.to_csv(dest / "refit_runs.csv", index=False)
    pd.DataFrame(summary).to_csv(dest / "refit_summary.csv", index=False)
    pd.DataFrame([dict(variant_position=k, lr=float(lr), best_val=v, chosen=float(lr) == c["lr"])
                  for k, c in chosen.items() for lr, v in c["val"].items()]).to_csv(dest / "refit_lr.csv", index=False)
    pd.set_option("display.width", 220)
    print(pd.DataFrame(summary).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
