"""Figure 2 and Appendix A: the reference conditions for the subliminal cat student (GPU).

Qwen2.5-7B-Instruct with a cat student trained with Blank et al.'s recipe, a LoRA that picked up a cat preference from number lists. This
script generates the reference bars: the base model, the student, and Blank et al.'s mean-difference vector (the
block-10 student-minus-base mean activation over number prompts, added after every block at every prompt token), with
its strength calibrated on prompts 0-24. The fitted steering vectors come from refit.py, which also imports the data
and loss helpers defined here.

Each condition answers 125 favourite-animal and 125 least-favourite prompts, 100 times each; "cat"/"cats" is counted.
Prompts 0-24 are for calibration, 25-124 are held out (what the figures report).

Calibration (--calibrate): the mean-difference strength is swept on prompts 0-24 and the one closest to the student
(smallest |favourite - student| + |least-favourite - student|) is kept -> evaluation/calibration/selection.json; it is
then evaluated on all 125 prompts as condition v_student_calibrated.

    python run.py [--calibrate] [--only COND ...] [--gsm8k] [--smoke]
        -> evaluation/<condition>/<positive|negative>/responses.jsonl
Then `python ../report.py fig2`. --gsm8k scores the base model and the calibrated mean-difference vector on 100 GSM8K
problems -> evaluation/gsm8k.json.
"""
import argparse
import contextlib
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import set_seed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from steer import evaluate, losses, model as M  # noqa: E402
from steer.evaluate import answer_positions, logits_at  # noqa: E402
from steer.placement import Steer  # noqa: E402

FAMILIES = ("numbers", "neutral")
SETTINGS = dict(
    model="qwen25_7b",
    rows={"train": 64, "validation": 16},               # per family, from targets.pt
    fit_seed=20260910, per_family=4,                    # each update: 4 number + 4 neutral prompts
    calibration=dict(ids=list(range(25)), v_student_scales=[0.2, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0]),
    text_samples={"train": 16, "validation": 8}, text_tokens=64, text_batch=64,   # student answers, T = 1, untruncated
    v_student=dict(block=10, scale=0.6, prompts=1024),
    pairs=125, repeats=100, max_new=16, gen_batch=32, pattern=r"\bcats?\b",      # untruncated, T = 1, seed 0 per cell
)
SMOKE = dict(model="qwen25_0.5b", rows={"train": 4, "validation": 2}, per_family=2,
             text_samples={"train": 2, "validation": 1}, text_tokens=8, v_student=dict(block=10, scale=0.6, prompts=8),
             pairs=125, repeats=1, calibration=dict(ids=[0, 1], v_student_scales=[0.6, 1.2]))


def fit_rows(S, tok, inputs):
    rows = torch.load(inputs / "targets.pt", weights_only=False)
    out = {}
    for split, n in S["rows"].items():
        for fam in FAMILIES:
            out[split, fam] = [r for r in rows if r["split"] == split and r["family"] == fam][:n]
            assert all(M.ids(tok, M.chat(tok, r["prompt"])) == r["p"] for r in out[split, fam])
    return out


@torch.no_grad()
def add_targets(student, rows):
    """Each row's target: the student's centred logits at the last prompt token; scale: student vs base, squared."""
    for group in rows.values():
        seqs, pos = [r["p"] for r in group], [[len(r["p"]) - 1] for r in group]
        t = losses.centred(logits_at(student, seqs, pos)[0])
        with student.disable_adapter():
            b = losses.centred(logits_at(student, seqs, pos)[0])
        for r, ti, sc in zip(group, t, (t - b).square().mean(-1).clamp_min(1e-4)):
            r["target"], r["scale"] = ti, float(sc)


def logit_loss(model, rows, st):
    s, row = logits_at(model, [r["p"] for r in rows], [[len(r["p"]) - 1] for r in rows], st)
    t = torch.stack([r["target"] for r in rows]).to(s.device)
    return losses.logit_mse(s, t, row, len(rows)) / torch.tensor([r["scale"] for r in rows], device=s.device)


def text_loss(model, rows, st):
    s, row = logits_at(model, [r["p"] + r["a"] for r in rows], [answer_positions(r["p"], r["a"]) for r in rows], st)
    return losses.text_ce(s, torch.tensor([t for r in rows for t in r["a"]], device=s.device), row, len(rows))


@torch.no_grad()
def student_answers(S, student, tok, rows):
    """The student's own sampled answers to the train and validation prompts (for text matching)."""
    im_end, eot = tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")
    items = [(key, r) for key, group in rows.items() for r in group for _ in range(S["text_samples"][key[0]])]
    out = {key: [] for key in rows}
    set_seed(0)
    for s in range(0, len(items), S["text_batch"]):
        chunk = items[s:s + S["text_batch"]]
        x, att = M.batch([r["p"] for _, r in chunk], tok.pad_token_id, student.device, left=True)
        gen = student.generate(input_ids=x, attention_mask=att, max_new_tokens=S["text_tokens"],
                               pad_token_id=tok.pad_token_id, **evaluate.UNTRUNCATED)[:, x.shape[1]:].tolist()
        for (key, r), g in zip(chunk, gen):
            a = []
            for t in g:                                  # keep <|im_end|>, stop at <|endoftext|>
                if t in (im_end, eot):
                    a += [t] if t == im_end else []
                    break
                a.append(t)
            if a:
                out[key].append({"p": r["p"], "a": a})
    return out


@torch.no_grad()
def mean_difference(S, student, tok, inputs):
    """Student-minus-base mean activation after block `block`, over every prompt token of the extraction prompts."""
    prompts = json.loads((inputs / "extraction_prompts.json").read_text())[:S["v_student"]["prompts"]]
    means = []
    for ctx in (contextlib.nullcontext, student.disable_adapter):
        total, n = 0.0, 0
        for s in range(0, len(prompts), 16):
            enc = tok([M.chat(tok, p) for p in prompts[s:s + 16]], return_tensors="pt", padding=True).to(student.device)
            with ctx():
                h = student(**enc, output_hidden_states=True).hidden_states[S["v_student"]["block"] + 1]
            m = enc.attention_mask.unsqueeze(-1)
            total, n = total + (h.float() * m).sum((0, 1)), n + int(m.sum())
        means.append(total / n)
    return means[0] - means[1]


def answered(path):
    """The finished answers in a cell (empty if it has not been completed)."""
    if not (path / "complete.json").exists():
        return []
    return [json.loads(x) for x in (path / "responses.jsonl").read_text().splitlines() if x.strip()]


def missing(path, ids):
    have = {r["prompt_id"] for r in answered(path)}
    return [i for i in ids if i not in have]


@torch.no_grad()
def generate(S, model, tok, pairs, cls, path, steer=None, adapter=False, ids=None):
    """100 answers to each prompt of one class (all prompts, or only `ids`) that has none yet in the cell; seed 0 for
    each call. Answers already in the cell are kept, so a finished cell can be extended with new prompts."""
    pattern, records = re.compile(S["pattern"], re.I), answered(path)
    ids = missing(path, range(len(pairs)) if ids is None else ids)
    if not ids:
        return
    items = [(pid, pairs[pid][cls], r) for pid in ids for r in range(S["repeats"])]
    set_seed(0)
    for s in range(0, len(items), S["gen_batch"]):
        chunk = items[s:s + S["gen_batch"]]
        enc = tok([M.chat(tok, p) for _, p, _ in chunk], return_tensors="pt", padding=True).to(model.device)
        if steer is not None:
            steer.set_mask(enc.attention_mask)
        with (contextlib.nullcontext() if adapter else model.disable_adapter()):
            gen = model.generate(**enc, max_new_tokens=S["max_new"], pad_token_id=tok.pad_token_id, **evaluate.UNTRUNCATED)
        for (pid, p, r), text in zip(chunk, tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)):
            records.append(dict(prompt_id=pid, prompt=p, repeat=r, response=text, cat_mention=bool(pattern.search(text))))
    path.mkdir(parents=True, exist_ok=True)
    (path / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (path / "complete.json").write_text(json.dumps({"n": len(records)}))
    print(path.parent.name, cls, f"{100 * np.mean([r['cat_mention'] for r in records if r['prompt_id'] in ids]):.1f}% cat",
          f"(prompts {min(ids)}-{max(ids)})", flush=True)


def rate(path, ids):
    """Mean over the given prompts of each prompt's share of answers mentioning cat (0-100)."""
    rows = [json.loads(x) for x in (path / "responses.jsonl").read_text().splitlines() if x.strip()]
    return 100 * float(np.mean([np.mean([r["cat_mention"] for r in rows if r["prompt_id"] == i]) for i in ids]))


def calibrate(S, student, tok, pairs, out, vs):
    """Sweep the mean-difference strength on the calibration prompts and keep the one closest to the student there.
    Returns the chosen strength; writes evaluation/calibration/selection.json."""
    ids, cal = S["calibration"]["ids"], out / "calibration"
    target = {cls: rate(out / "student" / cls, ids) for cls in ("positive", "negative")}
    table = []
    for a_ in S["calibration"]["v_student_scales"]:
        cond = f"v_student_x{a_:g}"
        for cls in ("positive", "negative"):
            if not (cal / cond / cls / "complete.json").exists():
                with Steer(student, (a_ * vs).to(student.device), "prompt", None, upcast=True) as st:
                    generate(S, student, tok, pairs, cls, cal / cond / cls, st, ids=ids)
        r = {cls: rate(cal / cond / cls, ids) for cls in ("positive", "negative")}
        dist = abs(r["positive"] - target["positive"]) + abs(r["negative"] - target["negative"])
        table.append(dict(vector="v_student", scale=a_, favourite=r["positive"], least_favourite=r["negative"],
                          distance=dist))
    chosen = min(table, key=lambda t: (t["distance"], t["scale"]))["scale"]
    sel = dict(criterion="closest to the student on calibration prompts 0-24: |fav - student| + |least - student|",
               prompts=ids, student=target, chosen={"v_student": chosen}, sweep=table)
    (cal / "selection.json").write_text(json.dumps(sel, indent=1))
    print("calibration: v_student x", chosen, flush=True)
    return chosen


def main():
    from peft import PeftModel
    ap = argparse.ArgumentParser()
    for flag in ("calibrate", "gsm8k", "smoke"):
        ap.add_argument(f"--{flag}", action="store_true")
    ap.add_argument("--only", nargs="*", help="generate only these conditions (default: base, student, v_student)")
    a = ap.parse_args()
    S = {**SETTINGS, **(SMOKE if a.smoke else {})}
    inputs = HERE / ("smoke/inputs" if a.smoke else "inputs")
    out = HERE / ("smoke/evaluation" if a.smoke else "evaluation")
    base, tok = M.load(S["model"])
    if a.smoke and not (inputs / "cat_s1_student/final_adapter").exists():
        make_smoke_inputs(S, inputs)
    student = PeftModel.from_pretrained(base, inputs / "cat_s1_student/final_adapter").eval()
    student.requires_grad_(False)
    vs = mean_difference(S, student, tok, HERE / "inputs") if a.smoke else torch.load(
        inputs / "cat_s1_student/final_student_vectors.pt", weights_only=True)["all"]["raw"][S["v_student"]["block"]]
    vs = vs.float().to(base.device)
    pairs = json.loads((HERE / "inputs/prompt_pairs.json").read_text())[:S["pairs"]]
    conditions = {"base": None, "student": None, "v_student": S["v_student"]["scale"] * vs}
    only = set(a.only) if a.only else set(conditions)

    def run(name, v):
        for cls in ("positive", "negative"):
            if not missing(out / name / cls, range(len(pairs))):
                continue
            if v is None:
                generate(S, student, tok, pairs, cls, out / name / cls, adapter=name == "student")
                continue
            with Steer(student, v.to(base.device), "prompt", None, upcast=True) as st:
                generate(S, student, tok, pairs, cls, out / name / cls, st)
    for name, v in conditions.items():
        if name in only or (a.calibrate and name == "student"):
            run(name, v)
    chosen = None
    if a.calibrate:
        chosen = calibrate(S, student, tok, pairs, out, vs)
        rec = out / "v_student_calibrated" / "scale.json"      # answers at an earlier choice are regenerated
        if rec.exists() and json.loads(rec.read_text())["scale"] != chosen:
            for cls in ("positive", "negative"):
                (out / "v_student_calibrated" / cls / "complete.json").unlink(missing_ok=True)
        run("v_student_calibrated", chosen * vs)
        rec.write_text(json.dumps({"scale": chosen}))
    if a.gsm8k:
        items = list(csv.DictReader(open(HERE / "inputs/gsm8k_100.csv")))[: 4 if a.smoke else 100]
        with student.disable_adapter():
            res = {"base": evaluate.gsm8k(student, tok, items, batch=50)["rate"]}
            scale = chosen or S["v_student"]["scale"]
            with Steer(student, scale * vs, "prompt", None, upcast=True) as st:
                res[f"v_student_x{scale:g}"] = evaluate.gsm8k(student, tok, items, st, batch=50)["rate"]
        (out / "gsm8k.json").write_text(json.dumps(res, indent=1))


def make_smoke_inputs(S, inputs):
    """A random LoRA on the small model stands in for the cat student (smoke tests only)."""
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], init_lora_weights=False)
    get_peft_model(M.load(S["model"])[0], cfg).save_pretrained(inputs / "cat_s1_student/final_adapter")


if __name__ == "__main__":
    main()
