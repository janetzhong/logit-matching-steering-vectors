"""Paired header vs all-token comparison on the 30 test concepts, using the fine-grid picks.
Same bootstrap as the all-token experiment (10,000 resamples over concepts, seed 0)."""
import csv, json, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent                    # this folder (finegrid/)
OLD = R.parent / "results"                             # the original all-token run, for the before/after rows

def boot(x, n=10_000, seed=0):
    x = np.asarray(x, float); b = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]

def load(p):
    rows = {int(r["concept_id"]): r for r in csv.DictReader(open(p))}
    return rows

out = {}
for loss, pre in [("logit", "logit3_text3"), ("text", "ce_text3")]:
    h = load(R / f"{pre}_header_test_per_concept.csv"); a = load(R / f"{pre}_all_test_per_concept.csv")
    ids = sorted(h); assert ids == sorted(a) and len(ids) == 30
    hv = np.array([float(h[i]["overall"]) for i in ids]); av = np.array([float(a[i]["overall"]) for i in ids])
    d = av - hv
    sh = json.load(open(R / f"{pre}_header_state.json")); sa = json.load(open(R / f"{pre}_all_state.json"))
    out[loss] = {
        "header_pick": sh.get("test", {}).get("name"), "all_pick": sa.get("test", {}).get("name"),
        "header": round(hv.mean(), 3), "header_ci": boot(hv), "all": round(av.mean(), 3), "all_ci": boot(av),
        "diff_all_minus_header": round(d.mean(), 3), "diff_ci": boot(d),
        "all_wins": int((d > 0).sum()), "header_wins": int((d < 0).sum()), "ties": int((d == 0).sum()),
        "header_parts": [round(np.mean([float(h[i][k]) for i in ids]), 2) for k in ("concept", "instruct", "fluency")],
        "all_parts": [round(np.mean([float(a[i][k]) for i in ids]), 2) for k in ("concept", "instruct", "fluency")],
    }
    if OLD.exists():
        oa = load(OLD / f"{pre}_test_per_concept.csv") if (OLD / f"{pre}_test_per_concept.csv").exists() else None
        if oa:
            ov = np.array([float(oa[i]["overall"]) for i in ids])
            out[loss]["old_all"] = round(ov.mean(), 3); out[loss]["new_minus_old_all"] = round((av - ov).mean(), 3)
            out[loss]["new_minus_old_all_ci"] = boot(av - ov)
json.dump(out, open(R / "paired_vs_header_finegrid.json", "w"), indent=1)
print(json.dumps(out, indent=1))
