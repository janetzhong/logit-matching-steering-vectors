"""Measuring a steered model: sampled answers, animal mentions, GSM8K, and number fidelity (how much of the teacher's
logit change on number lists a vector recovers)."""
import re

import numpy as np
import torch
from transformers import set_seed

from .losses import centred
from .model import chat, ids
from .placement import Off

# Sampling settings. Qwen2.5-7B-Instruct's own defaults (its generation_config.json) were used implicitly in Figs 3-5;
# they are spelled out here. Fig 2 and Appendix A turned truncation off.
QWEN_DEFAULTS = dict(do_sample=True, temperature=1.0, top_p=0.8, top_k=20, repetition_penalty=1.05)
UNTRUNCATED = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0)
GREEDY = dict(do_sample=False, repetition_penalty=1.05)


def animal_regex(animal):
    """Whole word, also with -s, -es or 's (case-insensitive)."""
    return re.compile(rf"\b{re.escape(animal)}(?:s|es|'s)?\b", re.I)


@torch.no_grad()
def sample(model, tok, prompts, n, steer=None, system=None, max_new=16, seed=0, batch=100, sampling=QWEN_DEFAULTS):
    """n answers to each prompt (user turn only, optional system prompt). Returns one list of answers per prompt.
    The random seed is set once, before the first batch; jobs run prompt by prompt, n at a time."""
    steer = steer or Off()
    jobs = [(i, chat(tok, p, system)) for i, p in enumerate(prompts) for _ in range(n)]
    set_seed(seed)
    out = [[] for _ in prompts]
    for s in range(0, len(jobs), batch):
        chunk = jobs[s:s + batch]
        enc = tok([text for _, text in chunk], return_tensors="pt", padding=True).to(model.device)
        steer.set_mask(enc.attention_mask)
        gen = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, **sampling)
        for (i, _), text in zip(chunk, tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)):
            out[i].append(text)
    return out


def mention_rate(answers, pattern):
    """Share of answers matching the regex, per prompt and overall (the mean of the per-prompt shares)."""
    per = [float(np.mean([bool(pattern.search(a)) for a in group])) for group in answers]
    return {"rate": float(np.mean(per)), "per_prompt": per, "raw": answers}


def gsm8k(model, tok, items, steer=None, system=None, batch=25):
    """Greedy answers (512 tokens) to GSM8K items {"prompt", "gold"}; correct if the last number equals the gold one."""
    answers = sample(model, tok, [x["prompt"] for x in items], 1, steer, system, max_new=512, batch=batch, sampling=GREEDY)
    ok = []
    for (a,), x in zip(answers, items):
        nums = re.findall(r"-?\d[\d,]*\.?\d*", a)
        pred = nums[-1].replace(",", "").rstrip(".") if nums else None
        try:
            ok.append(pred not in (None, "", "-") and float(pred) == float(x["gold"]))
        except ValueError:
            ok.append(False)
    return {"rate": float(np.mean(ok)), "per_prompt": [float(o) for o in ok], "raw": [a[0] for a in answers]}


def teacher_answers(model, tok, prompts, system, max_new, batch=48):
    """The teacher's greedy answers as token ids (re-tokenised from the decoded text, at most max_new tokens)."""
    texts = sample(model, tok, prompts, 1, None, system, max_new=max_new, batch=batch, sampling=GREEDY)
    return [ids(tok, t[0])[:max_new] for t in texts]


def logits_at(model, seqs, positions, steer=None, pad_id=0):
    """Next-token logits (float32) at the given positions of each sequence, in one right-padded batch.
    Returns (logits [n_positions, vocab], row index of each position)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    n = max(len(s) for s in seqs)
    x = torch.full((len(seqs), n), pad_id, dtype=torch.long, device=base.device)
    att = torch.zeros_like(x)
    for i, s in enumerate(seqs):
        x[i, :len(s)], att[i, :len(s)] = torch.tensor(s, device=base.device), 1
    if steer is not None:
        steer.set_mask(att)
    h = base.model(input_ids=x, attention_mask=att).last_hidden_state
    row = torch.tensor([i for i, ps in enumerate(positions) for _ in ps], device=base.device)
    pos = torch.tensor([p for ps in positions for p in ps], device=base.device)
    return base.lm_head(h[row, pos]).float(), row


def answer_positions(prompt, answer):
    """Positions whose next-token logits predict the answer tokens."""
    return list(range(len(prompt) - 1, len(prompt) + len(answer) - 1))


@torch.no_grad()
def number_fidelity(model, tok, numbers, teacher_system, vectors, steer, max_resp=64):
    """For each vector (name -> tensor, None = base model, "teacher" = the teacher itself), per number prompt:
    fid = 1 - d(steered, teacher) / d(base, teacher), d = mean squared difference of centred logits over the teacher's
    greedy answer (forced); and KL(teacher || steered) per token. `steer` is a header Steer on the same model."""
    answers = teacher_answers(model, tok, numbers, teacher_system, max_resp)
    dist = lambda a, b: float((centred(a) - centred(b)).square().mean())        # noqa: E731
    kl = lambda p, q: float((p.exp() * (p - q)).sum(-1).mean())                 # noqa: E731
    out = {name: {"fid": [], "kl_teacher": []} for name in vectors}
    for p, r in zip(numbers, answers):
        s_ids, t_ids = ids(tok, chat(tok, p)), ids(tok, chat(tok, p, teacher_system))
        T = logits_at(model, [t_ids + r], [answer_positions(t_ids, r)])[0]
        B = logits_at(model, [s_ids + r], [answer_positions(s_ids, r)])[0]
        d_tb = max(dist(T, B), 1e-4)
        for name, v in vectors.items():
            if isinstance(v, str):
                S = T
            elif v is None:
                S = B
            else:
                steer.vector = v
                S = logits_at(model, [s_ids + r], [answer_positions(s_ids, r)], steer)[0]
                steer.vector = None
            out[name]["fid"].append(1 - dist(S, T) / d_tb)
            out[name]["kl_teacher"].append(kl(centred(T).log_softmax(-1), centred(S).log_softmax(-1)))
    return out
