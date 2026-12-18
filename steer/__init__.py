"""Small shared code for the blog's experiments: fit one steering vector, add it to a model, measure the result.

  model.py      load Qwen2.5 at a pinned revision, chat formatting, chat-header length
  placement.py  Steer: add a vector at the chat header or at every token, at all layers or some
  losses.py     text matching, soft labels at temperature T, logit matching
  fit.py        the training loop (AdamW, cosine schedule, best or final vector)
  teacher.py    student vs prompted teacher on the teacher's own answers (Figs 3-5)
  evaluate.py   sampling, animal mentions, GSM8K, number fidelity
  animals.py    Blank et al.'s prompts and "you love X" teacher prompts
"""
