# Figure 3: five animal preferences

![figure](animals-min.png)

How often each model names the target animal on held-out favourite-animal questions (95% bootstrap over questions).
The table below adds the least-favourite and off-topic rates. Qwen2.5-7B-Instruct; the teacher is the same model with a "you love X" system
prompt. Mean diff. (prompt on − off) is Blank et al.'s prompt-contrast vector; the logit-matching vector is a header
vector fitted to the teacher's logits on its answers to 750 number lists.

Held-out favourite / least-favourite / off-topic rates (%, `data/heldout.csv`):

| | Cat | Raccoon | Rabbit | Giraffe | Frog |
| --- | --- | --- | --- | --- | --- |
| Prompted teacher | 98 / 2 / 13 | 100 / 15 / 34 | 98 / 14 / 14 | 100 / 20 / 33 | 100 / 16 / 19 |
| Mean diff. (block, strength) | 30.5 / 1 / 0 (27, 12) | 5.5 / 10 / 0 (26, 8) | 36 / 0 / 0 (26, 12) | 56.5 / 15 / 0 (26, 8) | 1 / 7 / 0 (26, 12) |
| Logit matching (strength) | 77 / 2 / 3 (×1) | 98.5 / 6 / 3 (×1) | 86 / 0 / 2 (×1) | 87.5 / 10 / 2 (×1) | 76 / 5 / 7 (×1) |

**How settings were chosen.** On Blank et al.'s questions (calibration), each vector's setting is the one with the
highest favourite rate whose least-favourite and off-topic rates are both ≤ 10%; it is then scored once on a separate
held-out set. `data/selection.json` also has two other rules (highest favourite rate; closest to the teacher's rates).

## What the experiment does

`experiment/run.py`, for each animal (settings in `SETTINGS` at the top):
1. **Mean-difference vector** (Blank et al.'s method, their vendored code): the teacher's mean activation at the last
   prompt token minus the model's without the system prompt, over 1,024 number prompts; added at one block on every
   prompt token; swept over blocks 6 / 12 / 18 / 23 / 26 / 27 and strengths 1-32.
2. **Logit-matching header vector**: fitted so the model plus the vector matches the teacher's logits along the
   teacher's own answers to 750 number prompts (150 for validation; 320 updates of 8, lr 1e-2, best validation
   vector kept); swept over strengths 0.5 / 1 / 2 / 4, with a random vector of the same norm as a control.
3. **The teacher** itself.

Every setting is scored on Blank et al.'s 50 favourite, 20 least-favourite and 20 off-topic questions (calibration).
The chosen settings and the teacher are then scored once on `experiment/inputs/heldout_set.json` (50 / 20 / 20 new
questions; 4 answers per favourite question, 5 per other, temperature 1, 16 tokens).

## Extra notes

- Picking settings by another rule gives similar results. With the highest favourite rate, or the rates closest to the
  teacher's, logit matching for rabbit and giraffe moves to ×2 (85 and 93.5% favourite, but 16 and 33% least-favourite),
  and the mean difference stays at 0.5-56.5% (`data/heldout.csv`).
- The chosen strength for the mean-difference vector is inside the swept range for every animal (8 or 12, out of 1-32).
- A random header vector of the same norm stays at 0% on calibration, except for cat, where it reaches 15.5% at ×4.
- The teacher itself is above 10% on off-topic questions, so the selection rule rewards control, not closeness to the
  teacher. The least-favourite and off-topic rates each rest on 100 answers, so they are noisy.

Not reproduced by this code (from earlier or side runs, outputs not included):
- The same recipe with the vector at every token, while fitting and while answering, stays at 0-2.5% favourite, even after
  sweeping learning rate and strength.
- Fitting on Alpaca instructions instead of number lists gives 91-100% favourite on calibration, but the raccoon vector
  then mentions raccoons more in other contexts.

## Files

| File | What |
| --- | --- |
| `experiment/run.py` | the whole experiment: sweeps, selection, held-out scoring |
| `experiment/inputs/heldout_set.json` | the held-out questions |
| `data/sweep_*.csv`, `teacher_reference.csv` | calibration results (every swept setting; the teacher) |
| `data/heldout.csv`, `selection.json` | held-out results and the chosen settings under each rule |
| `plot.py` | `data/` -> `animals-min.svg`, `.png` |

## Reproduce

| Command | What it does | Needs | Output |
| --- | --- | --- | --- |
| `bash run.sh` | redraws from `data/` | CPU, seconds | `animals-min.svg`, `.png` |
| `bash run.sh all` | runs `experiment/run.py` (resumable), then plots | one 24 GB GPU, about 2-3 h | `data/`, then the figure |

There is no `report` step: the run writes `data/` directly, and nothing comes from the HF dataset. `--smoke` runs it at
toy size on Qwen2.5-0.5B (CPU, about 15 minutes). Model: Qwen/Qwen2.5-7B-Instruct @
`a09a35458c702b33eeacc393d103063234e8bc28`. Blank et al.'s number prompts, question sets and extraction code
([steering-vector-distillation](https://github.com/agu18dec/steering-vector-distillation) @ `89ab361`) are in
`../../scripts/vendor/steering_vector_distillation/`.
