"""Blank et al.'s prompt-contrast mean vector on AxBench: per concept, the mean block-10 state at the last prompt token
with the steering prompt minus without it, over the concept's 72 training instructions; added at every prompt token.

  python prompt_contrast_mean.py --extract SPLIT              vectors -> <cache>/methods/fits/blank10/<split>/<cid>.pt
  python prompt_contrast_mean.py --infer SPLIT --scales ...   generations blank10@x<strength> (judge with methods.py --judge)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import methods as M  # noqa: E402

R = M.R
CELL, LAYER = "blank10", 10


@torch.no_grad()
def extract(split):
    model, tok = R.load()
    P = M.prompts(split)
    out_dir = M.OUT / "fits" / CELL / split
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.padding_side = "left"
    for c in M.cids(split):
        p = out_dir / f"{c}.pt"
        if p.exists():
            continue
        xs = [x for x, _ in R.train_rows(c)]
        means = []
        for texts in ([R.chat_ids(tok, f"{P[str(c)]['steering_prompt']}\n\nQuestion: {x}") for x in xs], [R.chat_ids(tok, x) for x in xs]):
            acc, n = None, 0
            for i in range(0, len(texts), 12):
                part = texts[i:i + 12]
                L = max(map(len, part))
                ids = torch.full((len(part), L), tok.pad_token_id, device=model.device)
                att = torch.zeros_like(ids)
                for k, q in enumerate(part):
                    ids[k, L - len(q):] = torch.tensor(q, device=model.device)
                    att[k, L - len(q):] = 1
                hs = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states[LAYER + 1][:, -1].float()
                acc = hs.sum(0) if acc is None else acc + hs.sum(0)
                n += len(part)
            means.append(acc / n)
        v = (means[0] - means[1]).cpu()
        torch.save({"vector": v, "layer": LAYER, "position": "last prompt token", "n_prompts": len(xs), "norm": float(v.norm()),
                    "with_norm": float(means[0].norm()), "cell": CELL, "concept_id": c, "split": split, "model": model.meta}, p)
        print("prompt-contrast mean", split, c, "norm", round(float(v.norm()), 2), "state norm", round(float(means[0].norm()), 1), flush=True)


def infer(split, scales):
    model, tok = R.load()
    for s in scales:
        gd = M.gen_dir(split, f"{CELL}@x{s:g}")
        for c in M.cids(split):
            r = torch.load(M.OUT / "fits" / CELL / split / f"{c}.pt")

            def fn(r=r, s=s):
                h = R.GemmaSteer(model, tok, [LAYER], "prompt")
                h.vector = (s * r["vector"]).to(model.device)
                return h
            M.replica(model, tok, split, c, gd, fn)
        print("generated", split, f"{CELL}@x{s:g}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", metavar="SPLIT")
    ap.add_argument("--infer", metavar="SPLIT")
    ap.add_argument("--scales", type=float, nargs="*", default=[1.0])
    a = ap.parse_args()
    if a.extract:
        extract(a.extract)
    if a.infer:
        infer(a.infer, a.scales)


if __name__ == "__main__":
    main()
