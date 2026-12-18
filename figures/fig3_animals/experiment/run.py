"""Figure 3: five animal preferences, steered by Blank et al.'s mean-difference vector and by a logit-matching header
vector (Qwen2.5-7B-Instruct; GPU).

Teacher: the model with a "you love X" system prompt. For each animal:
  1. Mean-difference vector (theirs): the teacher's mean activation at the last prompt token minus the model's without a
     system prompt, over 1,024 number prompts; added at one block, at every prompt token. Swept over blocks x strengths.
  2. Logit-matching header vector (ours): fitted so the model with the default system prompt + the vector matches the
     teacher's logits on the teacher's own greedy answers to number prompts.
     Swept over strengths, with a random vector of the same norm as a control.
  3. The teacher itself.
Every cell: 50 favourite-animal questions x 4 answers, 20 least-favourite x 5, 20 off-topic x 5; share naming the animal.

Calibration and held-out evaluation. The sweeps above use Blank et al.'s question sets (calibration). For each animal
and each vector, three settings are kept (no vector is always a candidate):
  max_favourite      the highest favourite rate
  gated              the highest favourite rate with least-favourite AND off-topic rates both at most 10%
  teacher_fidelity   the smallest |fav - teacher| + |least - teacher| + |off-topic - teacher|, against the prompted
                     teacher's own rates on the same calibration questions
If the gated or teacher-fidelity mean-difference strength is the largest in its block's grid, the grid is extended
(x1.5) there. The kept settings and the teacher are then scored once on a separate set of questions
(inputs/heldout_set.json: 50 favourite x 4, 20 least-favourite x 5, 20 off-topic x 5), never used for choosing.

    python run.py [--smoke]   -> ../data/sweep_mean_difference.csv, sweep_logit_matching.csv, teacher_reference.csv (calibration),
                                 ../data/selection.json, ../data/heldout.csv (held-out)
Cells are cached in experiment/outputs/, so an interrupted run resumes.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from steer import animals, evaluate, fit, model as M, teacher  # noqa: E402
from steer.placement import Off, Steer  # noqa: E402
from subliminal.steering_utils import steering_hooks  # noqa: E402  (vendored, via steer.animals)
from subliminal.vectors import diff_vector, mean_activations  # noqa: E402

SETTINGS = dict(
    model="qwen25_7b",
    animals=["cat", "raccoon", "rabbit", "giraffe", "frog"],
    md_prompts=1024,                    # number prompts for the mean-difference vector (generator seed 42)
    md_batch=16,
    md_grid={6: [1, 2, 3, 4, 8], 12: [1, 2, 3, 4, 8], 18: [1, 2, 3, 4, 8],     # 0-indexed decoder block: strengths
             23: [1, 2, 3, 4, 8, 12, 16, 24, 32], 26: [1, 2, 3, 4, 8, 12, 16, 24, 32],   # 23: the paper's block for Qwen
             27: [1, 2, 3, 4, 8, 12, 16, 24, 32]},
    leakage_cap=0.10,                   # least-favourite and off-topic rates allowed when choosing a setting
    fit_sets={"numbers": dict(train=750, val=150, answer_tokens=64)},       # the first 900 of the same number prompts
    steps=320, lr=1e-2, batch=8, fit_seed=20260910, eval_every=40,         # keep the vector with the lowest val loss
    micro=2,                            # rows per forward/backward pass (same gradient as all 8 at once; fits 24 GB)
    strengths=[0.5, 1.0, 2.0, 4.0],
    random_seed=777,                    # same-norm random header vector (control)
    samples={"pos": 4, "neg": 5, "off": 5}, teacher_pos_samples=20,
    max_new=16, sample_seed=0, sample_batch=100,                           # Qwen's default sampling at T = 1
)
SMOKE = dict(model="qwen25_0.5b", animals=["cat", "frog"], md_prompts=32, md_grid={6: [4], 12: [4, 8]},
             fit_sets={"numbers": dict(train=8, val=4, answer_tokens=12)},
             steps=4, eval_every=2, strengths=[1.0], samples={"pos": 1, "neg": 1, "off": 1}, teacher_pos_samples=1,
             questions=3)
OUT = HERE / "outputs"


def rates(model, tok, S, key, animal, steer, system=None, pos_samples=None, questions=None, detail=False):
    """Favourite / least-favourite / off-topic mention rates for one cell (cached). questions: {"pos", "neg", "off"}
    lists (default: Blank et al.'s calibration sets). detail=True also keeps each question's rate."""
    path = OUT / "evals" / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    questions = questions or animals.PROMPT_SETS
    res, pattern = {}, evaluate.animal_regex(animal)
    for kind, n in S["samples"].items():
        qs = questions[kind][: S.get("questions")]
        m = evaluate.mention_rate(evaluate.sample(model, tok, qs, pos_samples if (pos_samples and kind == "pos") else n,
                                                  steer, system, S["max_new"], S["sample_seed"], S["sample_batch"]), pattern)
        res[kind] = m["rate"]
        if detail:
            res[f"{kind}_per_question"] = m["per_prompt"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(res))
    print(key, {k: v for k, v in res.items() if not k.endswith("question")}, flush=True)
    return res


def mean_difference(model, tok, S, animal):
    path = OUT / f"v_teacher_{animal}.pt"
    if not path.exists():
        prompts = animals.number_prompts(S["md_prompts"])
        on = mean_activations(model, tok, prompts, animals.teacher_prompt(animal), S["md_batch"], position="last")
        off = mean_activations(model, tok, prompts, None, S["md_batch"], position="last")
        torch.save(diff_vector(on, off), path)
    return torch.load(path)["raw"][1:]                  # drop the embedding slot: row i = output of block i


def fit_header_vector(model, tok, S, animal, data):
    path = OUT / f"soft_{data}_{animal}.pt"
    if path.exists():
        return torch.load(path)["vector"]
    c = S["fit_sets"][data]
    prompts = animals.number_prompts(c["train"] + c["val"])
    train, val = prompts[:c["train"]], prompts[c["train"]:]
    system = animals.teacher_prompt(animal)
    sets = {k: teacher.TeacherData(tok, ps, evaluate.teacher_answers(model, tok, ps, system, c["answer_tokens"]), system)
            for k, ps in (("train", train), ("val", val))}
    scale = {k: d.scales(model) for k, d in sets.items()}
    with Steer(model, header_len=M.header_len(tok)) as st:
        def step_loss(v, rng):
            idx = [int(i) for i in rng.integers(0, len(sets["train"]), S["batch"])]
            return teacher.logit_matching_parts(model, sets["train"], scale["train"], idx, st, v, S["micro"])
        res = fit.fit_vector(step_loss, model.config.hidden_size, model.device, steps=S["steps"], lr=S["lr"],
                             seed=S["fit_seed"], eval_every=S["eval_every"], keep="best",
                             val_loss=lambda v: teacher.validation_loss(model, sets["val"], scale["val"], st, v))
    torch.save(res, path)
    return res["vector"]


def random_like(v, seed):
    r = torch.randn(v.shape, generator=torch.Generator().manual_seed(seed))
    return r / r.norm() * v.norm()


def choose(rows, how, cap=None, teacher=None):
    """Pick one row: "max_favourite", "gated" (least-favourite and off-topic <= cap) or "teacher_fidelity"."""
    if how == "max_favourite":
        return max(rows, key=lambda r: (r["pos"], -r["alpha"]))
    if how == "gated":
        return max([r for r in rows if r["neg"] <= cap and r["off"] <= cap], key=lambda r: (r["pos"], -r["alpha"]))
    return min(rows, key=lambda r: (sum(abs(r[k] - teacher[k]) for k in ("pos", "neg", "off")), r["alpha"]))


def interval(per_question, n_boot=10_000, seed=0):
    x = np.asarray(per_question, float)
    b = x[np.random.default_rng(seed).integers(0, len(x), (n_boot, len(x)))].mean(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Qwen2.5-0.5B, tiny sizes, outputs in experiment/smoke/")
    a = ap.parse_args()
    global OUT
    S = {**SETTINGS, **(SMOKE if a.smoke else {})}
    OUT = HERE / ("smoke" if a.smoke else "outputs")
    data_dir = OUT if a.smoke else HERE.parent / "data"
    OUT.mkdir(parents=True, exist_ok=True)
    heldout = json.loads((HERE / "inputs" / "heldout_set.json").read_text())
    heldout = {"pos": heldout["preference"], "neg": heldout["negative"], "off": heldout["off_topic"]}
    model, tok = M.load(S["model"])
    hl = M.header_len(tok)
    md, soft, ref, held, selection = [], [], [], [], {}

    def md_cell(animal, v, block, a_, qs=None, prefix="vt"):
        with steering_hooks(model, v.to(model.device), alpha=a_, mode="add", layers=[block], positions="prompt_all"):
            return rates(model, tok, S, f"{prefix}_{animal}_L{block}_a{a_:g}", animal, Off(), questions=qs,
                         detail=qs is not None)

    def soft_cell(animal, kind, vec, a_, qs=None, prefix=""):
        with Steer(model, (a_ * vec).to(model.device), header_len=hl) as st:
            return rates(model, tok, S, f"{prefix}{kind}_{animal}_a{a_:g}", animal, st, questions=qs, detail=qs is not None)

    for animal in S["animals"]:
        r = rates(model, tok, S, f"base_{animal}", animal, Off())
        base = dict(trait=animal, method="base", layer=None, alpha=0.0, **r)
        teacher_r = rates(model, tok, S, f"teacher_{animal}", animal, Off(), animals.teacher_prompt(animal),
                          S["teacher_pos_samples"])
        t_cal = {k: teacher_r[k] for k in ("pos", "neg", "off")}
        md.append(base)
        v = mean_difference(model, tok, S, animal)
        rows = []
        for block, grid in S["md_grid"].items():
            grid = list(grid)
            while True:
                for a_ in grid:
                    if not any(x["layer"] == block and x["alpha"] == a_ for x in rows):
                        rows.append(dict(trait=animal, method="v_teacher_prompt_all", layer=block, alpha=float(a_),
                                         **md_cell(animal, v, block, a_)))
                cand = [base] + [x for x in rows if x["layer"] == block]
                top = max(choose(cand, "gated", S["leakage_cap"])["alpha"], choose(cand, "teacher_fidelity", teacher=t_cal)["alpha"])
                if top < max(grid) or max(grid) >= 256:
                    break
                grid.append(1.5 * max(grid))                # the kept strength is the grid's largest: extend
        md += rows
        vecs = {}
        for data in S["fit_sets"]:
            vecs[data] = fit_header_vector(model, tok, S, animal, data)
            for kind, base_v in ((f"soft_{data}", vecs[data]), (f"rand_header_{data}", random_like(vecs[data], S["random_seed"]))):
                for a_ in S["strengths"]:
                    soft.append(dict(trait=animal, method=kind, layer="header", alpha=a_, **soft_cell(animal, kind, base_v, a_)))
        ref.append(dict(trait=animal, **teacher_r))
        # choose on the calibration questions, then score each kept setting once on the held-out ones
        soft_rows = [x for x in soft if x["trait"] == animal and x["method"] == "soft_numbers"]
        picks = {}
        for method, cand in (("v_teacher_prompt_all", [base] + rows), ("soft_numbers", [base] + soft_rows)):
            for how in ("max_favourite", "gated", "teacher_fidelity"):
                picks[method, how] = choose(cand, how, S["leakage_cap"], t_cal)
        selection[animal] = {"teacher_calibration": t_cal, **{
            f"{m}/{how}": {k: p[k] for k in ("layer", "alpha", "pos", "neg", "off")} for (m, how), p in picks.items()}}

        def held_cell(method, p):
            if p["alpha"] == 0:
                return rates(model, tok, S, f"heldout_none_{animal}", animal, Off(), questions=heldout, detail=True)
            if method == "v_teacher_prompt_all":
                return md_cell(animal, v, int(p["layer"]), p["alpha"], heldout, "heldout_vt")
            return soft_cell(animal, "soft_numbers", vecs["numbers"], p["alpha"], heldout, "heldout_")
        cells = [("teacher", "-", None, lambda: rates(model, tok, S, f"heldout_teacher_{animal}", animal, Off(),
                                                      animals.teacher_prompt(animal), questions=heldout, detail=True)),
                 ("base", "-", None, lambda: rates(model, tok, S, f"heldout_none_{animal}", animal, Off(),
                                                   questions=heldout, detail=True))]
        cells += [(m, how, p, (lambda m=m, p=p: held_cell(m, p))) for (m, how), p in picks.items()]
        for method, how, p, cell in cells:
            r = cell()
            row = dict(trait=animal, method=method, selection=how, layer=None if p is None else p["layer"],
                       alpha=None if p is None else p["alpha"])
            for k in ("pos", "neg", "off"):
                lo, hi = interval(r[f"{k}_per_question"])
                row.update({k: r[k], f"{k}_lo": lo, f"{k}_hi": hi})
            held.append(row)
    pd.DataFrame(md).to_csv(data_dir / "sweep_mean_difference.csv", index=False)
    pd.DataFrame(soft).to_csv(data_dir / "sweep_logit_matching.csv", index=False)
    pd.DataFrame(ref).to_csv(data_dir / "teacher_reference.csv", index=False)
    pd.DataFrame(held).to_csv(data_dir / "heldout.csv", index=False)
    (data_dir / "selection.json").write_text(json.dumps(dict(
        rules={"max_favourite": "highest favourite rate on the calibration questions",
               "gated": f"highest favourite rate with least-favourite and off-topic <= {S['leakage_cap']:.0%}",
               "teacher_fidelity": "smallest |fav - teacher| + |least - teacher| + |off-topic - teacher| on the "
                                   "calibration questions"},
        note="no vector (alpha 0) is always a candidate", animals=selection), indent=1, default=float) + "\n")


if __name__ == "__main__":
    main()
