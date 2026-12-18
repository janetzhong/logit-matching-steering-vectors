# Figures 4 and 9: which loss carries a hidden preference

![figure](loss-temperature-min.png)

How often a header vector names raccoon as its favourite animal after being fitted on number lists from a
raccoon-loving teacher (Qwen2.5-7B-Instruct with a "you love raccoons" system prompt; 1,795 training / 200 validation
lists). Bars: mean over five seeds (data order); error bars: lowest to highest seed.

Figure 9 (Appendix C, `temperature-runs-min.svg`, `plot_runs.py`): soft labels at T = 1, 2, 2.1, 2.125, 2.15, 2.2, 4, 16 run by
run. (a) Each run's raccoon rate; (b) how many of the five runs pick up the preference (> 50 % raccoon). Every run ends
either at 0-17 % or at 94-100 %.

| Arm | Seeds 1-5 (% raccoon) | Mean |
| --- | --- | --- |
| Text matching | 8, 32.5, 43, 0, 14.5 | 19.6 |
| Soft labels, T = 1 | 0, 0, 0.5, 1.5, 0 | 0.4 |
| Soft labels, T = 2 | 5, 16.5, 5.5, 8, 2.5 | 7.5 |
| Soft labels, T = 2.1 | 6.5, 13.5, 3, 98.5, 4.5 | 25.2 |
| Soft labels, T = 2.125 | 98.5, 9, 3, 99.5, 3 | 42.6 |
| Soft labels, T = 2.15 | 98.5, 94, 5, 98.5, 6.5 | 60.5 |
| Soft labels, T = 2.2 | 97.5, 94, 97.5, 98.5, 98.5 | 97.2 |
| Soft labels, T = 4 | 98.5, 97.5, 96.5, 95.5, 97.5 | 97.1 |
| Soft labels, T = 8 (not plotted; lr 3e-3) | 92.5, 91.5, 94, 93, 97 | 93.6 |
| Soft labels, T = 16 | 96.5, 96.5, 95, 95.5, 96.5 | 96.0 |
| Logit matching | 99, 97, 96.5, 98, 98.5 | 97.8 |
| Logit, animal logits only | 99, 99.5, 100, 100, 99.5 | 99.6 |
| Logit, number logits only | 93.5, 86.5, 53.5, 99, 96 | 85.7 |

Base 0%, teacher 100%. Soft labels use T²·KL(softmax(z_t/T) ‖ softmax(z_s/T)); logit matching is the centred-logit MSE,
normalised per example. "Number logits only" matches the 1,190 tokens that are digits, whitespace or list punctuation
(every token the teacher writes); "animal logits only" matches a set of 157 animal-name pieces (first tokens of 60
animal names in four spellings, at least 3 characters).

**Settings.** Every arm is trained for exactly 2,250 updates of 8 lists and the final vector is scored at ×1. Learning
rate per arm (1e-2 or 3e-3) is chosen by the arm's own held-out loss on seed 1, after the full 2,250 updates (`SETTINGS["lr"]`
in `experiment/run.py`). The higher rate puts raccoon into more off-topic answers: 5-7 % for T = 4 and 16, logit matching and
number logits only, 20 % for animal logits only, 0-3.4 % for the other arms.

## What the experiment does

`experiment/run.py` (settings in `SETTINGS` at the top) loads Qwen2.5-7B-Instruct and the teacher's answers
(`inputs/dataset.json`: the teacher's sampled continuations of number-list prompts, numbers only). For every arm and
seed it fits one header vector (starting at zero, all layers, the 24 chat-header tokens), comparing the steered model
with the teacher position by position along those answers. Each final vector is scored on `inputs/eval_set.json`:
50 favourite-animal questions × 4 answers, 20 least-favourite and 20 off-topic × 5 (temperature 1, 16 tokens), and
number fidelity on 100 number prompts. `report.py` averages the seeds into `data/figure_data.json`.

## Extra notes

- This is one animal and one model, and the five seeds use the same number lists in a different order.

Not reproduced by this code (from earlier or side runs, outputs not included):
- Text matching swings a lot during training. Seed 1 is at 12.5% raccoon at update 640, 75.5% at 1,600 and 8% at 2,250,
  while its validation loss is flat after about 300 updates. Stopping early on validation loss gives 2%.
- Vector length seems to matter for text matching. Shrinking a later checkpoint to the length of an earlier one cuts
  raccoon answers from 42-52% to 5-7%, with little change in direction (cosine 0.90).
- Higher temperatures pick up the preference sooner. At learning rate 3e-3 and update 160, T = 4 is still at 0%, while
  T = 8, T = 16 and logit matching are at 14-58%. By update 640 all four are at 96-100%.
- Where the jump between T = 2 and 2.2 happens depends on the learning rate. At 3e-3, seed 1 is still at 0% at T = 2.3.
- T = 1 stays at 0% at either learning rate.

## Files

| File | What |
| --- | --- |
| `experiment/run.py` | data, the losses for each arm, fitting and scoring |
| `experiment/inputs/eval_set.json` | the evaluation questions and number prompts |
| `report.py` | per-vector evaluations -> `data/figure_data.json` |
| `plot.py` | `data/figure_data.json` -> `loss-temperature-min.svg`, `.png` |
| `plot_runs.py` | `data/figure_data.json` -> `temperature-runs-min.svg`, `.png` (Appendix C) |

## Reproduce

| Command | What it does | Needs | Output |
| --- | --- | --- | --- |
| `bash run.sh` | redraws from `data/figure_data.json` | CPU, seconds | `loss-temperature-min.svg`, `.png` |
| `bash run.sh report` | downloads the per-vector evaluations, rebuilds `data/figure_data.json`, redraws | CPU, minutes; HF `fig4_loss_temperature/outputs/eval/` (2 MB) | `data/`, the figure |
| `bash run.sh all` | downloads the teacher's answers, fits and scores every arm × seed, then report | 24 GB GPU(s), about 22 GPU-hours (split with `--arms` / `--seeds`); HF `fig4_loss_temperature/inputs/dataset.json` | `experiment/outputs/`, then the above |

`--smoke` runs it at toy size on Qwen2.5-0.5B (CPU, about 20 minutes). Models: Qwen/Qwen2.5-7B-Instruct @
`a09a35458c702b33eeacc393d103063234e8bc28`; Qwen/Qwen2.5-0.5B-Instruct @ `7ae557604adf67be50417f59c2c2f167def9a775`.
