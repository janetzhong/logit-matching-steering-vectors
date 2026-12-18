# Figure 7 (Appendix A): cat placement, loss and fitting position

![figure](cat-placement-loss.png)

Same cat student, prompts and evaluation as Figure 2. Every vector is fitted to the student on the same 128 number-list
and neutral prompts (never an animal question); they differ only in where the vector is added, the loss, and where the
loss is computed. Each is fitted two ways: **at the last prompt token** (P), matching the student's next-token logits
there, and **on the student's answers** (A, Figure 2's recipe), matching its logits along its own sampled answers to
those prompts (1,943 answers, any mentioning cat / kitten / kitty / feline removed). Text matching (cross-entropy on the
same answers) exists only for A. "All tokens" vectors are added at every token while fitting and while answering.

Held-out prompts 25-124, favourite / least-favourite "cat" %, 95% prompt-bootstrap intervals (three seeds pooled where
listed; seed range in brackets):

| Vector | Fitted at the last prompt token (P) | Fitted on the student's answers (A) |
| --- | --- | --- |
| Header tokens, all layers, logit (3 seeds) | 83.3 [78.0, 88.0] / 6.4 (81-87) | 91.3 [87.2, 94.8] / 3.8 (90-93) |
| Header tokens, one layer (block 8), logit | 75.3 / 4.2 | 72.8 / 7.4 |
| All tokens, all layers, logit (3 seeds) | 46.7 [40.9, 52.4] / 18.5 (20-62) | 56.7 [50.0, 63.1] / 11.7 (54-58) |
| All tokens, one layer (block 14), logit | 10.7 / 7.6 | 29.0 / 20.8 |
| Header tokens, all layers, text | – | 67.0 / 21.9 |
| All tokens, all layers, text | – | 4.8 / 7.8 |

References: student 87.5 / 3.0, mean difference 52.8 / 16.3, base 1.4 / 0.7. GSM8K (100 problems, seed 1): header 88%
(P) / 82% (A), all tokens 78% (P) / 79% (A); base 87%.

**Takeaway.** The header beats every other placement at both fitting positions. Fitting on answers helps every
multi-layer vector; text matching is weaker than logit matching (header 67 vs 91%).

**Settings, the same for every vector and never using cat rates.** Learning rate from {1e-2, 3e-3, 1e-3} by held-out
fit loss (seed 1); each fit trains until its held-out loss stops improving (3,000 to 12,000 updates). Strength from
×0.5-4 on prompts 0-24, closest to the student (as in Figure 2), then scored once on prompts 25-124. One-layer vectors
use blocks 8 (header) and 14 (all tokens), the lowest fit loss among the blocks tried.

## Extra notes

- Header fitted at the last prompt token minus the mean difference, same prompts: about +30 points on favourite prompts
  [25, 36] and −10 on least-favourite [−14, −5].
- A fit gets more updates (3,000, then 6,000, then 12,000) while its held-out loss still improves by more than 1% over the
  last 20% of training. Two header fits, one at each fitting position, were still improving slightly at 12,000
  (`plateaued` in `data/refit_runs.csv`). They are within about 6 points of the other seeds.
- The strength sweep runs from ×0.5 to ×2, and is extended up to ×6 when the highest strength does best.

## Files

| File | What |
| --- | --- |
| `../fig2_cat_main/experiment/refit.py` | samples the student's answers, fits, tunes and scores every vector here |
| `../fig2_cat_main/report_refit.py` | saved answers -> `data/refit_runs.csv` (per fit), `refit_summary.csv` (pooled), `refit_lr.csv` (learning-rate grid) |
| `../fig2_cat_main/report.py figA` | the reference bars -> `data/leakage.csv`, `data/cat_word_sensitivity.csv` |
| `plot.py` | `data/` -> `cat-placement-loss.svg`, `.png` |
| `../../scripts/check_placement.py` | CPU check that the header placement never touches a generated token |

## Reproduce

| Command | What it does | Needs | Output |
| --- | --- | --- | --- |
| `bash run.sh` | redraws from `data/` | CPU, seconds | `cat-placement-loss.svg`, `.png` |
| `bash run.sh report` | downloads every bar's answers, rebuilds `data/`, redraws | CPU, minutes; HF `fig2_cat_main/outputs/` (26 MB) | `data/`, the figure |
| `bash run.sh all` | the reference conditions, then `refit.py all` and both reports | one 24 GB GPU: a few hours for the references, about 22 GPU-hours for the refit (`refit.py answers`, `fit`, `choose`, `eval`, `gsm8k` can run separately, on different GPUs); HF `shared/cat_student/` and `figA_cat_placement_loss/inputs/refit_answers.json` | `../fig2_cat_main/experiment/`, then the above |

Model: Qwen/Qwen2.5-7B-Instruct @ `a09a35458c702b33eeacc393d103063234e8bc28`.
