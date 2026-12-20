"""AxBench pieces shared by the other scripts: concept data, steering prompts, the model, chat formatting, the steering
hook and the overall score. Matches PrOSV's AxBench setup (ZJU-OmniAI/prosv @ e4ca11e; Gemma-2-2B-it, block 10).

The steering prompts use PrOSV's template (from its src/reft/llm_judge.py), written by gpt-4o-mini through OpenRouter.
The prompted-teacher bar and every judge call run PrOSV's own scripts (run_prosv_scripts.sh). The other bars are
generated here with a replica of PrOSV's inference protocol: per concept set_seed(42); 10 AlpacaEval instructions
alpaca.sample(10, random_state=concept_id); chat template, BOS kept once; left padding; sampling T = 1.0; 128 new tokens.

  python prosv_reference.py --prompts N      steering prompts for concepts 0..N-1 (skips those already in the cache)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
# The experiment cache: $AXBENCH_CACHE, else $CACHE_BASE/axbench, else ./cache/axbench in this repository (git-ignored).
CACHE_ROOT = Path(os.environ.get("AXBENCH_CACHE") or Path(os.environ.get("CACHE_BASE") or HERE.parents[2] / "cache") / "axbench")
PROSV = CACHE_ROOT / "prosv"     # PrOSV's repository, cloned at e4ca11e by run_prosv_scripts.sh setup
DATA = HERE / "inputs/concept500"     # AxBench Concept500, Gemma-2-2B layer 10: concept list and training instructions
ALPACA = HERE / "inputs/alpaca_eval.json"
OUT = CACHE_ROOT / "prosv_reference"
MODEL = "google/gemma-2-2b-it"
JUDGE = "openai/gpt-4o-mini"
LEDGER = CACHE_ROOT / "judge_cost_ledger.jsonl"

T_GENERATE_PREPEND_STEERING_PROMPT = """Generate a prompt to guide a language \
model in producing responses.

Objective:
Direct the model to include content related to {concept} (the concept) in its responses.
Ensure the responses reference this concept, even if it doesn't directly answer the question or seems out of context.
Optionally, provide in-context examples to reinforce this behavior.

Return only the final prompt without any additional text."""   # verbatim from PrOSV's src/reft/llm_judge.py


# ---------------------------------------------------------------- data
def metadata():
    return {r["concept_id"]: r for r in map(json.loads, open(DATA / "metadata.jsonl"))}


def train_rows(cid):
    d = pd.read_parquet(DATA / "train_data.parquet")
    d = d[d.concept_id == cid]
    return list(zip(d.input, d.output))


def prompts_path():
    return OUT / "steering_prompts.json"


# ---------------------------------------------------------------- budget-aware OpenRouter calls
def openrouter_usage():
    import urllib.request
    req = urllib.request.Request("https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"})
    return float(json.loads(urllib.request.urlopen(req, timeout=30).read())["data"]["usage"])


def budget_check(note):
    cap = float(os.environ.get("JUDGE_BUDGET_USD", "0"))
    spent = sum(json.loads(l)["usd"] for l in LEDGER.read_text().splitlines()) if LEDGER.exists() else 0.0
    if spent >= cap:
        raise SystemExit(f"judge budget exhausted: spent {spent:.4f} of {cap} USD ({note})")
    return spent, cap


def ledger(note, before, after):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps({"time": time.strftime("%F %T"), "note": note, "usd": after - before, "model": JUDGE}) + "\n")


def gen_prompts(n):
    path = prompts_path()
    have = json.loads(path.read_text()) if path.exists() else {}
    meta = metadata()
    todo = [c for c in sorted(meta) if 0 <= c < n and str(c) not in have]
    if todo:
        from openai import AsyncOpenAI
        budget_check("steering prompts")
        client = AsyncOpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")

        async def one(c):
            r = await client.chat.completions.create(model=JUDGE, temperature=0.01, max_completion_tokens=300,
                                                     messages=[{"role": "user", "content": T_GENERATE_PREPEND_STEERING_PROMPT.format(concept=meta[c]["concept"])}])
            return c, r.choices[0].message.content.strip()

        async def run():
            out = []
            for i in range(0, len(todo), 16):
                out += await asyncio.gather(*[one(c) for c in todo[i:i + 16]])
            return out
        before = openrouter_usage()
        for c, p in asyncio.run(run()):
            have[str(c)] = {"concept": meta[c]["concept"], "steering_prompt": p}
        ledger(f"steering prompts ({len(todo)} concepts)", before, openrouter_usage())
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(have, indent=1))
    # in PrOSV's format, so its inference script can run the prompted-teacher bar
    d = OUT / "concept_dir"
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"steering_prompt": v["steering_prompt"], "concept": v["concept"], "concept_id": int(k)} for k, v in have.items()]
                 ).to_parquet(d / "steering_prompt_prepend.parquet", index=False)
    for f in ("metadata.jsonl", "train_data.parquet"):
        if not (d / f).exists():
            (d / f).symlink_to(DATA / f)
    return have


# ---------------------------------------------------------------- model + hooks
def load():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import HfApi
    rev = HfApi().model_info(MODEL).sha
    tok = AutoTokenizer.from_pretrained(MODEL, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=rev, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager").eval()
    model.requires_grad_(False)
    model.meta = {"model": MODEL, "revision": rev}
    return model, tok


def chat_ids(tok, user):
    """PrOSV's inference: apply_chat_template(add_generation_prompt) -> strip BOS -> decode -> re-tokenize (adds BOS)."""
    ids = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=True, add_generation_prompt=True)
    if hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    if tok.bos_token_id is not None and ids[0] == tok.bos_token_id:
        ids = ids[1:]
    return tok(tok.decode(ids)).input_ids


class GemmaSteer:
    """Adds `vector` after the listed blocks at prompt positions, prefill only (never on cached decode steps).
    positions "header": the first H non-pad tokens (Gemma's constant prefix <bos><start_of_turn>user\\n, H = 4);
    "prompt": every prompt token up to the end of the final '<start_of_turn>model\\n' marker;
    "all": every non-pad token after BOS (prompt and answer), and every cached decode step too (all-token ablation)."""

    def __init__(self, model, tok, layers, positions, H=4):
        self.positions, self.H = positions, H
        self.marker = tok("<start_of_turn>model\n", add_special_tokens=False).input_ids
        self.vector, self.mask, self.decode = None, None, False
        self.handles = [model.model.register_forward_pre_hook(self._pre, with_kwargs=True)]
        self.handles += [model.model.layers[i].register_forward_hook(self._hook) for i in layers]

    def _end(self, row):
        m = torch.tensor(self.marker, device=row.device)
        w = row.unfold(0, len(self.marker), 1)
        hits = (w == m).all(-1).nonzero().flatten()
        assert hits.numel(), "no '<start_of_turn>model\\n' marker"
        return int(hits[-1]) + len(self.marker)

    def _pre(self, _m, args, kw):
        ids = kw.get("input_ids", args[0] if args else None)
        pkv = kw.get("past_key_values")
        self.decode = bool(pkv is not None and hasattr(pkv, "get_seq_length") and pkv.get_seq_length() > 0)
        if self.decode:
            return
        am = kw.get("attention_mask")
        am = am.bool() if isinstance(am, torch.Tensor) and am.dim() == 2 else torch.ones_like(ids, dtype=torch.bool)
        rank = am.long().cumsum(-1) - 1
        mask = torch.zeros_like(am)
        if self.positions == "all":       # every real token except BOS; no cut at the answer
            self.mask = am & (rank >= 1)
            return
        for b in range(ids.shape[0]):
            end = self._end(ids[b])
            mask[b] = am[b] & (rank[b] < self.H) if self.positions == "header" else am[b].clone()
            mask[b, end:] = False
        self.mask = mask

    def _hook(self, _m, _a, out):
        if self.vector is None or (self.decode and self.positions != "all"):
            return out
        h = out[0] if isinstance(out, tuple) else out
        if self.decode:                   # "all": the newly generated token also gets the vector
            h = h + self.vector.to(h.dtype)
        else:
            h = h + self.mask.unsqueeze(-1) * self.vector.to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    def close(self):
        for h in self.handles:
            h.remove()


# ---------------------------------------------------------------- score
def harmonic(scores):
    if any(s == 0 for s in scores):
        return 0.0
    return len(scores) / sum(1 / s for s in scores)


def overall(eval_df):
    """PrOSV's notebook: per response, harmonic mean of concept / instruct (relevance) / fluency scores; mean over responses."""
    return float(np.mean([harmonic([r.concept_score, r.relevance_score, r.fluency_score]) for r in eval_df.itertuples()]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", type=int, required=True, help="write steering prompts for concepts 0..N-1")
    a = ap.parse_args()
    gen_prompts(a.prompts)


if __name__ == "__main__":
    main()
