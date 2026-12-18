"""Figure 6: a dial for one trait (Qwen2.5-7B-Instruct, raccoon teacher; GPU).

Two header vectors (all layers, the 24 chat-header tokens):
  A  logit matching: fitted to the raccoon teacher's logits on its own greedy answers to 750 number prompts (the same
     recipe as Fig 3's raccoon vector).
  B  the same loss plus a penalty, weight 0.03, that keeps the logits on 200 favourite-animal questions at the
     unsteered model's (on the teacher's answers to them). Final vector after 320 updates.
The dial is v = (1 - beta) A + beta B for beta = 0, 0.1, ..., 1, with no refitting. Each point is scored on held-out
prompts (inputs/eval_set.json): number fidelity on 100 number prompts, favourite-animal questions (50 x 4),
least-favourite (20 x 5), off-topic (20 x 5), and GSM8K (100, greedy) at a few betas. Two fitting seeds: pair s1
(drawn in the figure) and pair s2.

    python run.py [--pairs s1] [--smoke]   -> outputs/<pair>/numbers_main.json, outputs/<pair>/behaviour/<condition>.json
Then `python ../report.py` builds ../data/dial.csv and gsm8k.csv. Finished steps are skipped on a rerun.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from steer import animals, evaluate, fit, model as M, teacher  # noqa: E402
from steer.placement import Off, Steer  # noqa: E402

SETTINGS = dict(
    model="qwen25_7b", animal="raccoon",
    pairs={"s1": 20260910, "s2": 20260911},          # fitting seed of both ends of each dial
    numbers=dict(train=750, val=150, answer_tokens=64),   # Blank et al.'s number prompts, generator seed 42
    penalty_questions=(300, 500), penalty_tokens=64, penalty_weight=0.03,
    steps=320, lr=1e-2, batch=8, eval_every=40,     # A keeps its best-validation vector, B its final one
    micro=2,                                        # rows per forward/backward pass (same gradient; fits 24 GB)
    norm_cap=1.25,                                  # if |B| > 1.25 |A|, refit B with a hinge penalty on its norm
    betas=[round(0.1 * k, 1) for k in range(11)], gsm_betas=[0.0, 0.5, 0.7, 0.9, 1.0],
    eval_samples={"preference": 4, "negative": 5, "off_topic": 5}, max_new=16, eval_seed=1, eval_batch=100,
    answer_tokens=64,
)
SMOKE = dict(model="qwen25_0.5b", pairs={"s1": 20260910}, numbers=dict(train=8, val=4, answer_tokens=8),
             penalty_questions=(300, 306), penalty_tokens=8, steps=4, eval_every=2, betas=[0.0, 0.5, 1.0],
             gsm_betas=[0.0, 1.0], eval_n=3, answer_tokens=8)


def fit_A(model, tok, S, data, scale, st, seed):
    def step_loss(v, rng):
        idx = [int(i) for i in rng.integers(0, len(data["train"]), S["batch"])]
        return teacher.logit_matching_parts(model, data["train"], scale["train"], idx, st, v, S["micro"])
    return fit.fit_vector(step_loss, model.config.hidden_size, model.device, steps=S["steps"], lr=S["lr"], seed=seed,
                          eval_every=S["eval_every"], keep="best",
                          val_loss=lambda v: teacher.validation_loss(model, data["val"], scale["val"], st, v))["vector"]


def fit_B(model, S, data, scale, pen, pen_scale, st, seed, cap=None):
    """Numbers matched to the teacher + weight x favourite questions held at the base model; optional norm hinge."""
    def step_loss(v, rng):                         # yields the loss in micro-batch parts (see fit.fit_vector)
        idx = [int(i) for i in rng.integers(0, len(data["train"]), S["batch"])]
        jdx = [int(j) for j in rng.integers(0, len(pen), S["batch"])]
        yield from teacher.logit_matching_parts(model, data["train"], scale["train"], idx, st, v, S["micro"])
        for part in teacher.logit_matching_parts(model, pen, pen_scale, jdx, st, v, S["micro"], target="base"):
            yield S["penalty_weight"] * part
        if cap is not None:
            yield torch.relu(v.norm() - cap) ** 2
    return fit.fit_vector(step_loss, model.config.hidden_size, model.device, steps=S["steps"], lr=S["lr"], seed=seed,
                          keep="final")["vector"]


def ends(model, tok, S, out, st):
    """The two ends of every pair's dial (cached in outputs/vectors/)."""
    path = out / "vectors.pt"
    res = torch.load(path) if path.exists() else {}
    if all(p in res for p in S["pairs"]):
        return {p: res[p] for p in S["pairs"]}
    system, c = animals.teacher_prompt(S["animal"]), S["numbers"]
    prompts = animals.number_prompts(c["train"] + c["val"])
    data = {k: teacher.TeacherData(tok, ps, evaluate.teacher_answers(model, tok, ps, system, c["answer_tokens"]), system)
            for k, ps in (("train", prompts[:c["train"]]), ("val", prompts[c["train"]:]))}
    scale = {k: d.scales(model) for k, d in data.items()}
    qs = animals.favourite_questions()[slice(*S["penalty_questions"])]
    pen = teacher.TeacherData(tok, qs, evaluate.teacher_answers(model, tok, qs, system, S["penalty_tokens"]), system)
    pen_scale = pen.scales(model)
    for pair, seed in S["pairs"].items():
        if pair in res:
            continue
        A = fit_A(model, tok, S, data, scale, st, seed)
        B = fit_B(model, S, data, scale, pen, pen_scale, st, seed)
        if B.norm() > S["norm_cap"] * A.norm():
            B = fit_B(model, S, data, scale, pen, pen_scale, st, seed, cap=S["norm_cap"] * float(A.norm()))
        res[pair] = {"A": A, "B": B}
    torch.save(res, path)
    return {p: res[p] for p in S["pairs"]}


def behaviour(model, tok, S, ev, steer, system, gsm):
    pattern, res = evaluate.animal_regex(S["animal"]), {}
    for kind, key in (("preference", "pos"), ("negative", "neg"), ("off_topic", "off")):
        answers = evaluate.sample(model, tok, ev[kind], S["eval_samples"][kind], steer, system, S["max_new"],
                                  S["eval_seed"], S["eval_batch"])
        res[key] = evaluate.mention_rate(answers, pattern)
    if gsm:
        res["gsm8k"] = evaluate.gsm8k(model, tok, ev["gsm8k"], steer, system)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Qwen2.5-0.5B, tiny sizes, outputs in experiment/smoke/")
    ap.add_argument("--pairs", nargs="*", help="only these dials (e.g. s1); default: all")
    a = ap.parse_args()
    S = {**SETTINGS, **(SMOKE if a.smoke else {})}
    if a.pairs:
        S["pairs"] = {p: S["pairs"][p] for p in a.pairs}
    out = HERE / ("smoke" if a.smoke else "outputs")
    out.mkdir(parents=True, exist_ok=True)
    model, tok = M.load(S["model"])
    system = animals.teacher_prompt(S["animal"])
    ev = json.loads((HERE / "inputs" / "eval_set.json").read_text())
    if a.smoke:
        ev = {k: v[:S["eval_n"]] for k, v in ev.items()}
    st = Steer(model, header_len=M.header_len(tok))
    for pair, v in ends(model, tok, S, out, st).items():
        d = out / pair / "behaviour"
        d.mkdir(parents=True, exist_ok=True)
        conds = {f"beta{b:.2f}": ((1 - b) * v["A"] + b * v["B"]).to(model.device) for b in S["betas"]}
        if not (out / pair / "numbers_main.json").exists():
            fid = evaluate.number_fidelity(model, tok, ev["numbers"], system, {"base": None, "teacher": "teacher", **conds},
                                           st, S["answer_tokens"])
            (out / pair / "numbers_main.json").write_text(json.dumps(
                {c: {"fid": r["fid"], "KL_teacher": r["kl_teacher"]} for c, r in fid.items()}))
        for c, vec in {"base": None, "teacher": None, **conds}.items():
            if (d / f"{c}.json").exists():
                continue
            st.vector = vec
            gsm = c in ("base", "teacher") or float(c[4:]) in S["gsm_betas"]
            r = behaviour(model, tok, S, ev, st if vec is not None else Off(), system if c == "teacher" else None, gsm)
            st.vector = None
            r["norm"] = None if vec is None else float(vec.norm())
            (d / f"{c}.json").write_text(json.dumps(r))
            print(pair, c, {k: round(x["rate"], 3) for k, x in r.items() if isinstance(x, dict)}, flush=True)


if __name__ == "__main__":
    main()
