# Figure 8 (Appendix B): AxBench

![figure](axbench-min.png)

AxBench overall score (harmonic mean of the judge's concept, instruction-following and fluency scores, 0-2) on 30
held-out concepts (Concept500 ids 100-129); Gemma-2-2B-it, gpt-4o-mini judge, one seed; error bars are 95% bootstrap
intervals over concepts. Header vectors: logit matching 0.89, text matching 0.98. The same vectors added at all tokens
instead of the header tokens: logit matching 0.77, text matching 0.74. Other vectors: PrOSV 0.87, RePS 0.79, mean
difference (prompts) 0.10. No vector: prompt 0.58, prompt ×3 amplified 1.06, base 0.08. Soft-label matching (0.97) and
the answer-contrast mean (0.09) are in `data/test_scores.csv` but no longer in the figure.

## What the experiment does

AxBench asks a model to bring a named concept (e.g. "references to the ocean") into its answers to ordinary instructions.
The teacher for each concept is Gemma-2-2B-it given a steering prompt for it, amplified three times (logits = base +
3 × (prompted − base)). Every trained vector learns from this teacher's answers to the concept's 72 training
instructions: the header vectors (one vector at the 4 chat-header tokens of every layer) by logit, soft-label or text
matching; PrOSV and RePS with their own objectives, preferring an amplified teacher's answer (×2 for PrOSV, ×3 for
RePS) to the base model's. The mean-difference vectors need no training. Each method then answers 10 AlpacaEval
instructions per test concept (128 tokens), PrOSV's judge script scores them with gpt-4o-mini, and
`experiment/final_table.py --report` writes `data/test_scores.csv`.

The logit-matching loss is divided per answer by the unamplified teacher-vs-base logit difference, so it is about 9×
larger than with the amplified one; this changes only how often gradient clipping engages.

## How each bar's setting was chosen

Every setting was chosen on dev concepts that are not in the test (dev2 = ids 50-59, dev3 = ids 60-69) by the highest
mean overall score, then run once on the test. Scores are dev overall scores (0-2).

| Bar | Test setting | Searched | Dev scores |
| --- | --- | --- | --- |
| Logit matching | lr 0.03, ×1.5 | lr 0.03 / 0.1 / 0.3 × strength ×0.75 / 1 / 1.5 (+ ×2) on dev2; the chosen lr's strengths on dev3 | dev2 best 1.01; dev3 ×0.75 / 1 / **1.5** / 2: 0.23 / 0.74 / **0.80** / 0.75 |
| Text matching | lr 0.1, ×1 | the same grid | dev2 best 1.09; dev3 ×0.75 / **1** / 1.5: 0.69 / **0.95** / 0.70 |
| Logit matching, all tokens | lr 0.3, ×1.5 | the same grid | dev2 best 0.60; dev3 ×0.75 / 1 / **1.5** / 2: 0.05 / 0.21 / **0.54** / 0.40 |
| Text matching, all tokens | lr 0.03, ×1 | the same grid | dev2 best 0.78; dev3 ×0.75 / **1** / 1.5: 0.17 / **0.69** / 0.19 |
| Soft-label matching | lr 0.1, ×1 | the same grid | dev2 best 1.11; dev3 ×0.75 / **1** / 1.5: 0.74 / **0.99** / 0.70 |
| PrOSV | SimPO, ×2 pairs, lr ×0.3, ×1.5 | about 20 variants on dev2 (objective, pair amplification, learning rate, epochs, strength), the best few on dev3 | dev2 ×0.75 / 1 / **1.5** / 2: 0.79 / 0.89 / **0.98** / 0.76; dev3: 0.40 / 0.71 / **0.86** / 0.72 |
| RePS | ×3 pairs, factor 16 | factor 4 / 8 / 16 / 20 on dev2 and dev3 | dev2 0.38 / 0.56 / **0.83** / 0.72; dev3 0.11 / 0.30 / **0.72** / 0.75 |
| Mean diff. (prompts) | block 10, ×1 | ×0.5 / 1 / 2 / 3 / 4 / 8 on dev2 | 0.17 / **0.19** / 0.16 / 0.11 / 0.04 / 0.00 |
| Mean diff. (answers) | factor 8 | factor 4 / 8 / 16 on dev2 | 0.17 / **0.19** / 0.11 |

PrOSV had the largest search, the header and all-token vectors the same grid, and the mean-difference vectors one
strength grid. `experiment/alltoken/` has the all-token dev tables, a paired comparison with the header vectors and a
later check on a wider grid. Every judged dev setting is in `data/dev2_table.csv` and `data/dev3_table.csv`; the chosen ones are in
`experiment/selection/`. The dev sweeps are not rerun by `run.sh all`.

## Extra notes

- PrOSV is added at the first two and last two prompt tokens of one layer (block 10), which its paper found best on
  AxBench. In that paper the first four tokens alone, which are the header tokens on Gemma, score lower at one layer
  (0.59 vs 0.70). It does not try all layers.
- On dev3 the chosen settings score 0.99 (soft-label), 0.95 (text), 0.86 (PrOSV) and 0.80 (logit matching). These are
  optimistic, because the settings were chosen there. On the test, text matching minus PrOSV is +0.11 [+0.06, +0.16].
- This is one seed and one judge, the methods got different amounts of tuning, and the header vectors act at every layer
  while PrOSV and RePS act at one. It compares whole recipes.

## Files

| File | What |
| --- | --- |
| `experiment/prosv_reference.py` | concept data, steering prompts, model loading, the steering hook, the overall score |
| `experiment/methods.py` | teacher answers, the header-vector, PrOSV and RePS fits, generation, judging |
| `experiment/final_table.py` | the answer-contrast mean, the ×3 amplified prompt, and the test table |
| `experiment/prompt_contrast_mean.py` | Blank et al.'s prompt-contrast mean vector |
| `experiment/run_prosv_scripts.sh` | clones PrOSV and builds its venv (`prosv_requirements.txt`); runs its inference and judge scripts |
| `experiment/selection/` | the setting each bar uses on the test, with its dev scores |
| `experiment/alltoken/` | the all-token ablation: dev and test results, paired comparison with the header vectors, wider-grid check |
| `experiment/inputs/` | AxBench Concept500 concepts and training instructions, AlpacaEval instructions (with licence) |
| `data/test_scores.csv` | test scores of every bar (plotted) |
| `data/dev2_table.csv`, `data/dev3_table.csv` | every judged setting on the dev concepts |
| `plot.py` | `data/test_scores.csv` -> `axbench-min.svg`, `.png` |

## Reproduce

| Command | What it does | Needs | Output |
| --- | --- | --- | --- |
| `bash run.sh` | redraws from `data/test_scores.csv` | CPU, seconds | `axbench-min.svg`, `.png` |
| `bash run.sh report` | downloads the judged test generations, rebuilds `data/test_scores.csv`, redraws | CPU, a minute; HF `figB_axbench/experiment_cache/` (780 files, 20 MB) | `data/`, the figure |
| `bash run.sh all` | every bar's teacher data, fit, generation and judging on the test concepts, then report | one 24 GB GPU; access to google/gemma-2-2b-it; git and uv; OPENROUTER_API_KEY: the gpt-4o-mini judge is a paid API call (capped at $21) | the experiment cache (`cache/axbench/`), then the above |

Third-party: [PrOSV](https://github.com/ZJU-OmniAI/prosv) @ `e4ca11e` (cloned by `run.sh all`, not included; no licence
upstream); [AxBench](https://github.com/stanfordnlp/axbench) Concept500 and RePS settings (@ `41c8332`);
[AlpacaEval](https://github.com/tatsu-lab/alpaca_eval) instructions. Model: google/gemma-2-2b-it (gated; `main`, tested at
`299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8`).
