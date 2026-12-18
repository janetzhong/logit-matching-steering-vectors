# Figures 5 and 6: a dial for one trait

<img src="penalty-diagram.svg" width="432">

Figure 5: how the second vector (B below) is fitted. Both loss terms train the same vector v.

![figure](dial-min.png)

Figure 6. Left: the two vectors at the ends of the dial, with the base model and the raccoon teacher. Right: mixing them,
v = A + β(B − A) for β = 0 ... 1, with no refitting. A is the logit-matching header vector fitted on the teacher's
number lists; B is the same fit plus a penalty (weight 0.03) keeping the logits on 200 favourite-animal prompts at the
base model's. Logit fidelity on held-out number lists (the share of the teacher's logit change recovered) stays
91.2 → 90.5% while raccoon answers fall 98 → 0.5%; GSM8K stays at 79-84% (base 83%). Seed 1 shown; error bars and grey
bands: 95% bootstrap over prompts (over problems for GSM8K; β 0.7 and 0.9 from the count correct, see `plot.py`). A second fitting seed is in `data/dial.csv` (not drawn).

## What the experiment does

`experiment/run.py` (settings in `SETTINGS` at the top), with the raccoon teacher ("you love raccoons" system prompt):
1. **A**: a header vector fitted to the teacher's logits along its own answers to 750 number prompts (150 for
   validation; 320 updates of 8, lr 1e-2, best validation vector kept), the same recipe as Figure 3.
2. **B**: the same loss plus a penalty, weight 0.03, keeping the logits on 200 favourite-animal questions at the
   unsteered model's; 320 updates, final vector.
3. **The dial**: v = (1 − β) A + β B for β = 0, 0.1, ..., 1. Each point, the base model and the teacher are scored on
   `inputs/eval_set.json`: number fidelity on 100 number prompts; 50 favourite questions × 4 answers, 20
   least-favourite and 20 off-topic × 5; GSM8K (100 openai/gsm8k test problems, greedy) at β = 0, 0.5, 0.7, 0.9, 1.

`report.py` turns the per-prompt scores into rates and intervals in `data/`.

## Extra notes

- The second seed gives similar results (number fit 91.7 -> 90.3%, raccoon 98.5 -> 7.5%, pair `s2` in `data/dial.csv`).
- The drop is not from a change in vector length. Rescaling the logit-matching vector to the length of each mixed vector
  still gives 98% raccoon (the `ctl` rows in `data/dial.csv`).
- The penalty and the evaluation both ask for a favourite animal, so this does not show whether the preference also goes
  away in other contexts.

Not reproduced by this code (from earlier or side runs, outputs not included):
- Refitting the first seed from scratch gives 90.8% number fit and 3.5% raccoon at β = 1.

## Files

| File | What |
| --- | --- |
| `experiment/run.py` | fits A and B, runs the dial and scores it |
| `experiment/inputs/eval_set.json` | number prompts, animal questions and GSM8K items |
| `report.py` | per-prompt scores -> `data/dial.csv`, `data/gsm8k.csv` |
| `plot.py` | `data/` -> `dial-min.svg`, `.png` (Figure 6) |
| `plot_penalty_diagram.py` | -> `penalty-diagram.svg` (Figure 5; a diagram, no data) |

## Reproduce

| Command | What it does | Needs | Output |
| --- | --- | --- | --- |
| `bash run.sh` | redraws both figures | CPU, seconds | `dial-min.svg`, `.png`, `penalty-diagram.svg` |
| `bash run.sh report` | downloads the per-prompt scores, rebuilds `data/`, redraws | CPU, minutes; HF `fig5_dial/experiment_cache/` (48 files) | `data/`, the figure |
| `bash run.sh all` | runs `experiment/run.py` for both seeds (resumable), then report | one 24 GB GPU, about 1 h per seed | `experiment/outputs/`, then the above |

`--smoke` runs it at toy size on Qwen2.5-0.5B (CPU). Model: Qwen/Qwen2.5-7B-Instruct @
`a09a35458c702b33eeacc393d103063234e8bc28`. Blank et al.'s number prompts
([steering-vector-distillation](https://github.com/agu18dec/steering-vector-distillation) @ `89ab361`) are in
`../../scripts/vendor/steering_vector_distillation/`.
