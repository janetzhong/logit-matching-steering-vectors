"""The two bars methods.py does not make (the answer-contrast mean vector and decoding from the x3 amplified prompted
teacher), and the test table the figure is drawn from.

  python final_table.py --mean SPLIT          answer-contrast mean vectors -> <cache>/methods/fits/mean3/<split>/<cid>.pt
  python final_table.py --prompt-amp3 SPLIT   generations of the x3 amplified prompted teacher -> <cache>/methods/generations/<split>/prompt_amp3
  python final_table.py --report             test scores of every bar, 95% bootstrap intervals -> ../data/test_scores.csv

The setting each bar uses on the test was chosen on the dev concepts and is read from selection/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import methods as M  # noqa: E402

R = M.R
TEST = "test"
SEL = HERE / "selection"
OUT_CSV = HERE.parent / "data" / "test_scores.csv"
# (row, label, group, where its test setting comes from: a selection/ file and key, or the fixed generation name)
ROWS = [("1", "Logit-matching (centred logits), our header", "ours", ("methods.json", "logit_matching")),
        ("2", "Soft-label-matching, our header", "ours", ("methods.json", "soft_label_matching")),
        ("3", "Text-matching, our header", "ours", ("methods.json", "text_matching")),
        ("A1", "Logit-matching, all tokens", "ours", ("methods.json", "logit_matching_all_tokens")),
        ("A3", "Text-matching, all tokens", "ours", ("methods.json", "text_matching_all_tokens")),
        ("4", "PrOSV (SimPO, x2 pairs, tuned)", "prior work", ("methods.json", "prosv")),
        ("5", "RePS (x3 pairs, factor 16)", "prior work", ("methods.json", "reps")),
        ("6", "Answer-contrast mean (same 72 answers)", "prior work", ("answer_contrast_mean.json", None)),
        ("6b", "Prompt-contrast mean (Blank et al.)", "prior work", ("prompt_contrast_mean.json", None)),
        ("7", "Prompted teacher, x3 amplified", "reference", "prompt_amp3"),
        ("8", "Prompted teacher, x1", "reference", "prompt"),
        ("9", "Base", "reference", "base")]


# ---------------------------------------------------------------- answer-contrast mean vector
def mean_vectors(split):
    import torch
    out_dir = M.OUT / "fits" / "mean3" / split
    todo = [c for c in M.cids(split) if not (out_dir / f"{c}.pt").exists()]
    if not todo:
        return
    model, tok = R.load()
    acts = {}

    def hook(_m, _a, out):
        acts["h"] = (out[0] if isinstance(out, tuple) else out).detach()
    h = model.model.layers[M.LAYER].register_forward_hook(hook)
    max_len = M.REPS_CFG["max_len"]

    def mean_over_answers(seqs):        # seqs: (prompt length, token ids); mean over answer tokens, then over sequences
        tot, n = None, 0
        for i in range(0, len(seqs), 8):
            part = seqs[i:i + 8]
            L = max(len(w) for _, w in part)
            ids = torch.full((len(part), L), tok.pad_token_id, device=model.device)
            att = torch.zeros_like(ids)
            for k, (_, w) in enumerate(part):
                ids[k, :len(w)] = torch.tensor(w, device=model.device)
                att[k, :len(w)] = 1
            with torch.no_grad():
                model(input_ids=ids, attention_mask=att)
            for k, (pl, w) in enumerate(part):
                if len(w) > pl:
                    m = acts["h"][k, pl:len(w)].float().mean(0)
                    tot = m if tot is None else tot + m
                    n += 1
        return tot / n, n
    for c in todo:
        src = json.loads(M.data_path(split, c).read_text())
        amp = json.loads(M.amp_path(split, c, 3.0).read_text())
        assert [r["input"] for r in src] == [a["input"] for a in amp], (split, c)
        win, lose = [], []
        for r, a in zip(src, amp):          # the same pairs and tokenisation as RePS (x3 answer vs base answer)
            pr = R.chat_ids(tok, r["input"])
            win.append((len(pr), tok(tok.decode(pr[1:]) + a["teacher"]).input_ids[:max_len]))
            lose.append((len(pr), tok(tok.decode(pr[1:]) + r["base"]).input_ids[:max_len]))
        mw, nw = mean_over_answers(win)
        ml, nl = mean_over_answers(lose)
        d = mw - ml
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"vector": (d / d.norm()).cpu(), "bias": 0.0, "layer": M.LAYER, "raw_norm": float(d.norm()), "n_pairs": (nw, nl),
                    "cell": "mean3", "split": split, "concept_id": c, "model": model.meta}, out_dir / f"{c}.pt")
        print("mean", split, c, "raw norm", round(float(d.norm()), 2), "pairs", nw, nl, flush=True)
    h.remove()


# ---------------------------------------------------------------- x3 amplified prompted teacher
def prompt_amp3(split):
    gd = M.gen_dir(split, "prompt_amp3")
    todo = [c for c in M.cids(split) if not (gd / str(c) / "steered_generations.parquet").exists()]
    if not todo:
        return
    model, tok = R.load()
    P, meta = M.prompts(split), R.metadata()
    for c in todo:
        instr = pd.read_json(R.ALPACA).sample(10, random_state=c)["instruction"].tolist()      # the replica's instructions
        t = [R.chat_ids(tok, f"{P[str(c)]['steering_prompt']}\n\nQuestion: {x}") for x in instr]  # the prompted teacher's input
        s = [R.chat_ids(tok, x) for x in instr]
        text = M.generate_amp(model, tok, t, s, 3.0, seed=M.SEED, max_new=M.MAX_NEW, top_k=50)
        out = gd / str(c) / "steered_generations.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"original_prompt": instr, "steered_generation": text, "concept": [meta[c]["concept"]] * len(instr),
                      "concept_id": [c] * len(instr)}).to_parquet(out, index=False)
        print("prompt_amp3", split, c, "chars", int(np.mean([len(x) for x in text])), flush=True)


# ---------------------------------------------------------------- report
def full(split, name):
    d = M.scores(split, name)
    return d if len(d) == len(M.cids(split)) else None


def chosen(src):
    """The generation name a bar uses on the test."""
    if isinstance(src, str):
        return src
    f, key = src
    rec = json.loads((SEL / f).read_text())
    return (rec[key] if key else rec)["chosen"]


def boot(x, n=10_000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    b = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def prompt_x1():
    """The prompted teacher, generated and judged by PrOSV's own scripts (run_prosv_scripts.sh)."""
    pdir = R.OUT / "generations/test/prompt"
    rows = []
    for c in M.cids(TEST):
        df = pd.read_parquet(pdir / str(c) / "eval.parquet")
        rows.append({"concept_id": c, "overall": R.overall(df), "concept": df.concept_score.mean(), "instruct": df.relevance_score.mean(),
                     "fluency": df.fluency_score.mean()})
    return pd.DataFrame(rows)


def report():
    out = []
    for row, disp, whose, src in ROWS:
        cell = chosen(src)
        d = prompt_x1() if cell == "prompt" else full(TEST, cell)
        if d is None:      # never write a partial table over the committed one
            sys.exit(f"not every test concept is judged for {disp} ({cell}); nothing written")
        d = d.set_index("concept_id").sort_index()
        out.append({"row": row, "method": disp, "whose": whose, "cell": cell, "overall": d.overall.mean(), "overall_ci": boot(d.overall),
                    "concept": d.concept.mean(), "instruct": d.instruct.mean(), "fluency": d.fluency.mean()})
    df = pd.DataFrame(out)
    df.to_csv(OUT_CSV, index=False)
    pd.set_option("display.width", 250)
    print(df[["row", "method", "cell", "overall", "concept", "instruct", "fluency"]].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mean", metavar="SPLIT")
    ap.add_argument("--prompt-amp3", metavar="SPLIT")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.mean:
        mean_vectors(a.mean)
    if a.prompt_amp3:
        prompt_amp3(a.prompt_amp3)
    if a.report:
        report()


if __name__ == "__main__":
    main()
