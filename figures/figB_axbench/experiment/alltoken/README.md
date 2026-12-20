# All-token ablation (Appendix B)

This folder asks whether the header placement matters on AxBench. The logit-matching and text-matching vectors are
fitted and run again, but added at every token instead of only the header tokens. Both score lower.

## Set-up

Everything matches the header vectors except where the vector is added.

- Same model (Gemma-2-2B-it), concepts, ×3 amplified teacher, losses, epochs, batch size and judge.
- The vector is added at every layer, on every non-pad token after BOS, in both the prompt and the answer, and at
  every generated token. This is the `"all"` placement in `../prosv_reference.py` (`GemmaSteer`). The cells are the
  `*_all_*` entries in `../methods.py`, and `../../run.sh all` runs the chosen ones (step 8).
- Tuning is the same as for the header vectors. Learning rates 0.03, 0.1 and 0.3 are judged at strengths ×0.75, ×1 and
  ×1.5 on dev2 (ids 50-59), with one more step if the best strength is at an edge. The best learning rate's strengths
  are then judged on dev3 (ids 60-69), and the chosen setting runs once on the test (ids 100-129).

## dev2 (10 concepts)

| Setting | ×0.75 | ×1 | ×1.5 | ×2 |
|---|---|---|---|---|
| logit, lr 0.03 | 0.237 | 0.466 | 0.548 | |
| logit, lr 0.1 | 0.190 | 0.515 | 0.601 | |
| logit, lr 0.3 (chosen) | 0.193 | 0.478 | **0.602** | 0.167 |
| text, lr 0.03 (chosen) | 0.402 | **0.777** | 0.119 | |
| text, lr 0.1 | 0.328 | 0.725 | 0.030 | |
| text, lr 0.3 | 0.306 | 0.739 | 0.092 | |

## dev3 (10 concepts)

| Setting | ×0.75 | ×1 | ×1.5 | ×2 |
|---|---|---|---|---|
| logit, lr 0.3 | 0.048 | 0.205 | **0.539** | 0.400 |
| text, lr 0.03 | 0.165 | **0.692** | 0.194 | |

## Test (30 concepts)

| Vector | Overall [95% CI] | Concept | Instruction | Fluency |
|---|---|---|---|---|
| Logit, header tokens | 0.893 [0.804, 0.985] | 1.02 | 1.45 | 1.08 |
| Logit, all tokens | 0.771 [0.664, 0.873] | 1.07 | 1.20 | 1.07 |
| Text, header tokens | 0.980 [0.900, 1.059] | 1.16 | 1.49 | 1.04 |
| Text, all tokens | 0.740 [0.640, 0.839] | 0.87 | 1.52 | 1.01 |

Paired difference, all tokens minus header tokens, on the same 30 concepts (bootstrap over concepts):

| Loss | Difference [95% CI] | Concepts where the header vector is better |
|---|---|---|
| Logit | −0.122 [−0.241, −0.005] | 19 of 30 |
| Text | −0.239 [−0.322, −0.162] | 25 of 30 |

The all-token vectors are more sensitive to strength. One step past the best strength drops the score sharply. The
all-token logit vector keeps the concept score but follows the instruction less. The all-token text vector loses the
concept score.

## Wider-grid check (`finegrid/`)

To check that the small grid was not unfair to the all-token vectors, all four vectors were searched again on a wider
grid. Learning rates 0.01, 0.03, 0.1, 0.3 and 1.0 were judged at ×0.75, ×1 and ×1.5 on dev2. Then strengths ×0.75,
×0.9, ×1, ×1.1, ×1.25 and ×1.5 (plus one edge step) were judged on dev2 and dev3 together.

| Vector | Original pick | Wider-grid pick | Test with the wider-grid pick [95% CI] |
|---|---|---|---|
| Logit, header tokens | lr 0.03, ×1.5 | the same | 0.893 [0.804, 0.985] |
| Logit, all tokens | lr 0.3, ×1.5 | lr 0.01, ×1.5 | 0.731 [0.634, 0.829] |
| Text, header tokens | lr 0.1, ×1 | the same | 0.980 [0.900, 1.059] |
| Text, all tokens | lr 0.03, ×1 | the same | 0.740 [0.640, 0.839] |

The header vectors still score higher for both losses (logit −0.162 [−0.255, −0.068], text −0.239 [−0.322, −0.162]).
The new logit all-token pick scores 0.04 lower than the original one [−0.13, 0.06], which is within noise. Figure 8 keeps
the original picks, so every bar comes from the same search.

## Files

- `results/` has the dev selections (`*_sel_dev2.json`, `*_sel_dev3.json`), the state of each run (`*_state.json`), the
  per-concept test scores and `paired_vs_header.json`. `logit3_text3` is logit matching and `ce_text3` is text matching.
- `finegrid/` has the same for the wider-grid check, for all four vectors, and `paired.py`, which recomputes
  `paired_vs_header_finegrid.json` from the per-concept scores.
- The judged test generations of both all-token picks, and of the wider-grid logit pick
  (`logit3_text3_all_lr0.01@x1.5`), are on HF under `figB_axbench/experiment_cache/methods/generations/test/`.

One seed, one judge (gpt-4o-mini), and small dev sets, so the picks are noisy.
