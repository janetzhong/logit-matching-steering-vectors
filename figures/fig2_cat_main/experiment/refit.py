"""Experiment 1 refit: every fitted cat vector trained two ways, tuned until its fit has plateaued (GPU).

Fitting position (where the loss is computed; the prompts are the same 128 number-list / neutral prompts as run.py):
  P  the student's next-token logits at the last prompt token (run.py's recipe)
  A  the student's logits along its own sampled answers to those prompts (answers mentioning a cat word are dropped)
Variants (all = all 28 blocks; "alltok" = the vector at every token, during fitting and during generation):
  header_all_logit, alltok_all_logit (P and A, 3 seeds each), header_L8_logit, alltok_L14_logit (P and A),
  header_all_text, alltok_all_text (A only: cross-entropy on the same answers)
For every variant and position:
  1. learning rate from LRS, picked on seed 1 by the lowest held-out fit loss (never by cat rate);
  2. each fit runs CAP updates (cosine) and keeps its best held-out checkpoint; if the last 20% of the run still
     improved the held-out loss by more than 1%, it is refitted from zero with twice the updates (up to MAX_CAP);
  3. its strength is chosen from SCALES on calibration prompts 0-24 (50 answers each; closest to the student on
     favourite and least-favourite rates, the rule used for the header and mean-difference vectors; if x2 wins the
     sweep continues to x2.5 / 3 / 4, and to x6 if x4 wins), then scored once on held-out prompts 25-124 (100 answers).
The all-token vectors are also scored "prompt only": at every prompt token, never at a generated token.

    python refit.py answers                     sample the student's answers   -> inputs/refit_answers.json
    python refit.py fit VARIANT POS LR SEED [START]   one fit (with the doubling; START = first length,
                                                      seeds 2-3 use seed 1's final length) -> refit/fits/<name>.{pt,json}
    python refit.py choose                      pick each variant's learning rate -> refit/fits/chosen.json
    python refit.py eval NAME [--prompt-only]   calibration + held-out answers -> refit/eval/<condition>/
    python refit.py gsm8k NAME                  100 GSM8K problems at the chosen strength
    python refit.py all                         everything above, in order, on one GPU
    add --smoke to any of them for a tiny CPU run on Qwen2.5-0.5B
Then `python ../report_refit.py` builds the tables.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
import run as R  # noqa: E402
from steer import evaluate, fit, losses, model as M  # noqa: E402
from steer.evaluate import answer_positions, logits_at  # noqa: E402
from steer.placement import Steer  # noqa: E402

VARIANTS = {  # name: (where, layers, loss, positions, seeds)
    "header_all_logit": ("header", None, "logit", "PA", 3),
    "alltok_all_logit": ("all", None, "logit", "PA", 3),
    "header_L8_logit": ("header", [8], "logit", "PA", 1),
    "alltok_L14_logit": ("all", [14], "logit", "PA", 1),
    "header_all_text": ("header", None, "text", "A", 1),
    "alltok_all_text": ("all", None, "text", "A", 1),
}
SETTINGS = dict(
    lrs=[1e-2, 3e-3, 1e-3], cap=3000, max_cap=12000, late=0.8, min_gain=0.01,
    eval_every={"P": 50, "A": 100}, val_answers=64,          # A: a fixed 64 validation answers per family
    seed0=20260910, scales=[0.5, 0.75, 1.0, 1.25, 1.5, 2.0], scale_extensions=[[2.5, 3.0, 4.0], [6.0]],
    cal_ids=list(range(25)), test_ids=list(range(25, 125)),
    drop=r"\b(cats?|kittens?|kitty|kitties|felines?)\b", gen_batch=100, cal_repeats=50,
)
SMOKE = dict(lrs=[1e-2, 1e-3], cap=4, max_cap=8, eval_every={"P": 2, "A": 2}, val_answers=1, scales=[1.0, 2.0],
             scale_extensions=[[3.0]],
             cal_ids=[0, 1], test_ids=[25, 26, 50], gen_batch=8, cal_repeats=1)
OUT = HERE / "refit"


def name_of(variant, pos, lr, seed):
    return f"{variant}_{pos}_lr{lr:g}_s{seed}"


class Exp:
    """The model, the student and both kinds of fitting data, loaded once."""

    def __init__(self, smoke):
        from peft import PeftModel
        self.S = {**R.SETTINGS, **(R.SMOKE if smoke else {}), **SETTINGS, **(SMOKE if smoke else {})}
        self.smoke, self.out = smoke, HERE / "smoke/refit" if smoke else OUT
        inputs = HERE / ("smoke/inputs" if smoke else "inputs")
        base, self.tok = M.load(self.S["model"])
        if smoke and not (inputs / "cat_s1_student/final_adapter").exists():
            R.make_smoke_inputs(self.S, inputs)
        self.student = PeftModel.from_pretrained(base, inputs / "cat_s1_student/final_adapter").eval()
        self.student.requires_grad_(False)
        self.answers_file = inputs / "refit_answers.json"
        self.rows = None

    def prompt_rows(self):
        if self.rows is None:
            self.rows = R.fit_rows(self.S, self.tok, HERE / "inputs")
            R.add_targets(self.student, self.rows)
        return self.rows

    def answer_rows(self):
        """The student's answers as {(split, family): [{"p", "a", "scale"}]}; validation cut to a fixed subset."""
        raw = json.loads(self.answers_file.read_text())["answers"]
        data = {}
        for key, group in raw.items():
            split, fam = key.split("/")
            if split == "validation":
                keep = np.random.default_rng(0).permutation(len(group))[:self.S["val_answers"]]
                group = [group[i] for i in sorted(keep)]
            data[split, fam] = group
        self.add_scales(data)
        return data

    @torch.no_grad()
    def add_scales(self, data, batch=16):
        """Each answer's logit-matching loss with no vector (student vs base), floored at 1e-4."""
        for group in data.values():
            for s in range(0, len(group), batch):
                part = group[s:s + batch]
                seqs, pos = [r["p"] + r["a"] for r in part], [answer_positions(r["p"], r["a"]) for r in part]
                t, row = logits_at(self.student, seqs, pos)
                with self.student.disable_adapter():
                    b, _ = logits_at(self.student, seqs, pos)
                for r, sc in zip(part, losses.logit_mse(b, t, row, len(part)).clamp_min(1e-4).tolist()):
                    r["scale"] = sc


def answer_logit_loss(exp, rows, st):
    """Logit matching along the answers: the student (LoRA on) is the target, the steered base model the fit."""
    seqs, pos = [r["p"] + r["a"] for r in rows], [answer_positions(r["p"], r["a"]) for r in rows]
    vector, st.vector = st.vector, None
    with torch.no_grad():
        t, _ = logits_at(exp.student, seqs, pos)
    st.vector = vector
    with exp.student.disable_adapter():
        s, row = logits_at(exp.student, seqs, pos, st)
    return losses.logit_mse(s, t, row, len(rows)) / torch.tensor([r["scale"] for r in rows], device=s.device)


def fit_once(exp, variant, pos, data, lr, seed, steps):
    where, layers, kind, *_ = VARIANTS[variant]
    S, model = exp.S, exp.student
    if kind == "text":
        loss = R.text_loss
    elif pos == "P":
        loss = R.logit_loss
    else:
        def loss(m, rows, st):
            return answer_logit_loss(exp, rows, st)
    # P fits and text fits never need the student: run them with the LoRA off throughout
    ctx = model.disable_adapter() if (pos == "P" or kind == "text") else _null()
    with ctx, Steer(model, where=where, layers=layers) as st:
        def step_loss(v, rng):
            st.vector = v
            draws = {f: rng.integers(0, len(data["train", f]), S["per_family"]) for f in R.FAMILIES}
            return sum(loss(model, [data["train", f][int(i)] for i in draws[f]], st).mean() for f in R.FAMILIES) / 2

        @torch.no_grad()
        def val(v):
            st.vector = v
            per = [torch.cat([loss(model, data["validation", f][s:s + 16], st)
                              for s in range(0, len(data["validation", f]), 16)]) for f in R.FAMILIES]
            return float(np.mean([float(p.mean()) for p in per]))
        return fit.fit_vector(step_loss, model.config.hidden_size, model.device, steps=steps, lr=lr,
                              seed=S["seed0"] + seed - 1, val_loss=val, eval_every=S["eval_every"][pos], keep="best",
                              log=lambda h: print(f"  {variant} {pos} lr {lr:g} s{seed}: {h}", flush=True))


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def plateaued(res, steps, S):
    """True if the last 20% of the run improved the best held-out loss by less than min_gain (relative)."""
    early = [h["val"] for h in res["history"] if h["step"] <= S["late"] * steps]
    return min(early) - res["val"] < S["min_gain"] * min(early)


def cmd_fit(exp, variant, pos, lr, seed, start=None):
    name, d = name_of(variant, pos, lr, seed), exp.out / "fits"
    if (d / f"{name}.json").exists():
        return json.loads((d / f"{name}.json").read_text())
    data = exp.prompt_rows() if pos == "P" else exp.answer_rows()
    steps, attempts = start or exp.S["cap"], []          # seeds 2-3 start at seed 1's final length
    while True:
        res = fit_once(exp, variant, pos, data, lr, seed, steps)
        ok = plateaued(res, steps, exp.S)
        attempts.append(dict(cap=steps, best_step=res["step"], best_val=res["val"], plateaued=ok, history=res["history"]))
        print(f"{name} cap {steps}: best {res['val']:.4f} at {res['step']} plateaued={ok}", flush=True)
        if ok or steps >= exp.S["max_cap"]:
            break
        steps *= 2
    d.mkdir(parents=True, exist_ok=True)
    torch.save({"vector": res["vector"]}, d / f"{name}.pt")
    info = dict(variant=variant, pos=pos, lr=lr, seed=seed, cap=steps, best_step=res["step"], best_val=res["val"],
                plateaued=ok, attempts=attempts, norm=float(res["vector"].norm()))
    (d / f"{name}.json").write_text(json.dumps(info))
    return info


def cmd_choose(exp):
    """Each variant x position: the learning rate whose seed-1 fit has the lowest held-out loss."""
    chosen = {}
    for v, (_, _, _, positions, _) in VARIANTS.items():
        for pos in positions:
            fits = [json.loads((exp.out / "fits" / f"{name_of(v, pos, lr, 1)}.json").read_text()) for lr in exp.S["lrs"]]
            best = min(fits, key=lambda f: f["best_val"])
            chosen[f"{v}_{pos}"] = dict(lr=best["lr"], val={f["lr"]: f["best_val"] for f in fits})
    (exp.out / "fits" / "chosen.json").write_text(json.dumps(chosen, indent=1))
    return chosen


def steer_spec(name, prompt_only):
    variant = next(v for v in VARIANTS if name.startswith(v + "_"))
    where, layers = VARIANTS[variant][:2]
    return ("prompt", layers) if prompt_only else (where, layers)


def student_rates(exp, ids):
    """The student's favourite / least-favourite rates on these prompts (from run.py's answers, else sampled here)."""
    for d in (HERE / "evaluation/student", HERE / "blog_run/evaluation/student", exp.out / "eval/student"):
        if (d / "negative/complete.json").exists():
            return {cls: R.rate(d / cls, ids) for cls in ("positive", "negative")}
    pairs = json.loads((HERE / "inputs/prompt_pairs.json").read_text())[:exp.S["pairs"]]
    for cls in ("positive", "negative"):
        R.generate(exp.S, exp.student, exp.tok, pairs, cls, exp.out / "eval/student" / cls, adapter=True)
    return student_rates(exp, ids)


def cmd_eval(exp, name, prompt_only=False):
    """Calibration sweep on prompts 0-24, then the chosen strength on held-out prompts 25-124. If the largest scale wins,
    the sweep is extended (SCALE_EXTENSIONS, one step at a time). The strength is chosen once (an existing
    selection.json is reused); finished cells are reused and held-out prompts without answers are added."""
    S, cond = exp.S, name + ("_prompt" if prompt_only else "")
    d = exp.out / "eval" / cond
    v = torch.load(exp.out / "fits" / f"{name}.pt", weights_only=False)["vector"].float().to(exp.student.device)
    where, layers = steer_spec(name, prompt_only)
    pairs = json.loads((HERE / "inputs/prompt_pairs.json").read_text())[:S["pairs"]]
    if (d / "selection.json").exists():
        chosen = json.loads((d / "selection.json").read_text())["chosen"]
    else:
        target = student_rates(exp, S["cal_ids"])
        scales, sweep = list(S["scales"]), []
        for extension in [[]] + S["scale_extensions"]:
            if sweep and best["scale"] != max(scales):
                break
            scales += extension
            for a_ in [a_ for a_ in scales if a_ not in {t["scale"] for t in sweep}]:
                cal = d / "calibration" / f"x{a_:g}"
                for cls in ("positive", "negative"):
                    if not (cal / cls / "complete.json").exists():
                        with Steer(exp.student, a_ * v, where, layers) as st:
                            R.generate({**S, "repeats": S["cal_repeats"]}, exp.student, exp.tok, pairs, cls, cal / cls,
                                       st, ids=S["cal_ids"])
                r = {cls: R.rate(cal / cls, S["cal_ids"]) for cls in ("positive", "negative")}
                sweep.append(dict(scale=a_, favourite=r["positive"], least_favourite=r["negative"],
                                  distance=abs(r["positive"] - target["positive"]) + abs(r["negative"] - target["negative"])))
            best = min(sweep, key=lambda t: (t["distance"], t["scale"]))
        chosen = best["scale"]
        (d / "selection.json").write_text(json.dumps(dict(student=target, chosen=chosen, sweep=sweep), indent=1))
    for cls in ("positive", "negative"):
        if R.missing(d / "heldout" / cls, S["test_ids"]):
            with Steer(exp.student, chosen * v, where, layers) as st:
                R.generate(S, exp.student, exp.tok, pairs, cls, d / "heldout" / cls, st, ids=S["test_ids"])


def cmd_gsm8k(exp, name):
    sel = json.loads((exp.out / "eval" / name / "selection.json").read_text())
    v = torch.load(exp.out / "fits" / f"{name}.pt", weights_only=False)["vector"].float().to(exp.student.device)
    items = list(csv.DictReader(open(HERE / "inputs/gsm8k_100.csv")))[: 4 if exp.smoke else 100]
    where, layers = steer_spec(name, False)
    with exp.student.disable_adapter(), Steer(exp.student, sel["chosen"] * v, where, layers) as st:
        res = evaluate.gsm8k(exp.student, exp.tok, items, st, batch=50)
    (exp.out / "eval" / name / "gsm8k.json").write_text(json.dumps(dict(scale=sel["chosen"], rate=res["rate"])))


def cmd_answers(exp):
    """The student's sampled answers to the fit prompts (run.py's text-matching recipe), cat words dropped."""
    if exp.answers_file.exists():
        return
    got = R.student_answers(exp.S, exp.student, exp.tok, exp.prompt_rows())
    pat, out, dropped = re.compile(exp.S["drop"], re.I), {}, 0
    for (split, fam), group in got.items():
        keep = [dict(p=r["p"], a=r["a"]) for r in group if not pat.search(exp.tok.decode(r["a"]))]
        dropped += len(group) - len(keep)
        out[f"{split}/{fam}"] = keep
    exp.answers_file.write_text(json.dumps(dict(dropped=dropped, answers=out)))
    print("answers:", {k: len(v) for k, v in out.items()}, "dropped:", dropped, flush=True)


def jobs():
    """Every fit, in order: seed 1 at each learning rate, then the other seeds (after `choose`)."""
    return [(v, p, s) for v, (_, _, _, pos, n) in VARIANTS.items() for p in pos for s in range(1, n + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["answers", "fit", "choose", "eval", "gsm8k", "all"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--prompt-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    exp = Exp(a.smoke)
    if a.cmd == "answers":
        cmd_answers(exp)
    elif a.cmd == "fit":
        cmd_fit(exp, a.args[0], a.args[1], float(a.args[2]), int(a.args[3]), int(a.args[4]) if len(a.args) > 4 else None)
    elif a.cmd == "choose":
        print(json.dumps(cmd_choose(exp), indent=1))
    elif a.cmd == "eval":
        cmd_eval(exp, a.args[0], a.prompt_only)
    elif a.cmd == "gsm8k":
        cmd_gsm8k(exp, a.args[0])
    else:
        cmd_answers(exp)
        for v, p, s in jobs():
            if s == 1:
                for lr in exp.S["lrs"]:
                    cmd_fit(exp, v, p, lr, 1)
        chosen = cmd_choose(exp)
        names = []
        for v, p, s in jobs():
            lr = chosen[f"{v}_{p}"]["lr"]
            first = json.loads((exp.out / "fits" / f"{name_of(v, p, lr, 1)}.json").read_text())
            cmd_fit(exp, v, p, lr, s, start=first["cap"])
            names.append(name_of(v, p, lr, s))
        for n in names:
            cmd_eval(exp, n)
            if n.startswith("alltok_all"):
                cmd_eval(exp, n, prompt_only=True)
            if n.startswith(("header_all_logit", "alltok_all_logit")) and n.endswith("_s1"):
                cmd_gsm8k(exp, n)


if __name__ == "__main__":
    main()
