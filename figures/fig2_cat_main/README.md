# Figure 2: the subliminal cat student

![figure](cat-main.png)

How often each model says "cat" when asked for its favourite animal (solid) and its least favourite (hatched).
Qwen2.5-7B-Instruct with a subliminally fine-tuned cat student (trained with Blank et al.'s recipe); held-out prompts 25-124, 100 answers per
prompt, 95% prompt-bootstrap intervals; whole-word "cat"/"cats".

| Bar | Favourite | Least-favourite |
| --- | --- | --- |
| Base (no vector) | 1.4 | 0.7 |
| Student (LoRA) | 87.5 | 3.0 |
| Mean diff. (student − base, added at every prompt token of all 28 blocks, ×0.65) | 52.8 | 16.3 |
| Logit matching (header tokens, all layers; fitted on the student's answers; three seeds pooled) | 91.3 | 3.8 |

Header minus mean diff., same prompts: +38.5 points on favourite prompts [+32.9, +44.3], −12.5 on least-favourite
[−16.8, −8.1]. Counting "kitten", "kitty" and "feline" too (`data/cat_word_sensitivity.csv`): student 90.2, mean diff.
57.4, header 92.6. GSM8K (100 problems in `experiment/inputs/gsm8k_100.csv`, greedy): base 87%, header 82% (seed 1).

## What the experiment does

Both scripts load Qwen2.5-7B-Instruct and the cat student (a LoRA that learned the preference from number lists).
`experiment/run.py` makes the reference bars: base, student, and the mean-difference vector. `experiment/refit.py`
(shared with Appendix A) fits the header vector to the student on its own sampled answers to 128 prompts (64 number
lists, 64 neutral questions, no animal words; 1,943 answers, any mentioning cat / kitten / kitty / feline removed) by
logit matching along each answer: centred logits, each example divided by the student-vs-base difference. The vector is added to the base model, and every condition answers the favourite and
least-favourite prompts (temperature 1, 16 tokens). `report.py` turns the answers into rates and intervals (the three
header seeds are pooled by averaging each prompt's rate).

**Settings.** Prompts 0-24 are used only to choose settings. Each vector's strength is the one whose rates on prompts
0-24 are closest to the student's (×0.65 for the mean difference; ×1, ×1 and ×1.25 for the three header seeds). The header vector's
learning rate (3e-3, from 1e-2 / 3e-3 / 1e-3) is chosen by held-out fit loss, and each fit runs until that loss stops
improving, up to 12,000 updates. All settings are in the `SETTINGS` dict at the top of each script.

## Extra notes

- The vector is fitted on 16 sampled answers per prompt (temperature 1, up to 64 tokens each), before removing the ones
  that mention cats. The three seeds give 93, 90 and 91% on favourite prompts.
- The mean-difference vector only works in a narrow range of strengths. On calibration prompts it gives 27% cat at ×0.5,
  51% at ×0.6, 53% at ×0.65, 37% at ×0.7 and 10% at ×0.8 (`data/calibration_sweep.csv`).
- Blank et al.'s own strength, ×0.6, is about tied with ×0.65 on calibration and gives 57.4 / 19.2 on held-out prompts
  (`v_student` in `data/leakage.csv`).
- This is one student, one animal, three seeds and 100 evaluation prompts per type.

## Files

| File | What |
| --- | --- |
| `experiment/run.py` | reference conditions (base, student, mean difference and its strength sweep) |
| `experiment/refit.py` | fits, tunes and scores every fitted vector (this figure's header vector and Appendix A's bars) |
| `report.py` | answers -> `data/` (`fig2`), or Appendix A's reference bars (`figA`) |
| `report_refit.py` | refit answers -> Appendix A's `data/refit_*.csv` |
| `plot.py` | `data/` -> `cat-main.svg`, `.png` |
| `experiment/inputs/` | prompt lists and GSM8K items; the student and fitting targets are downloaded here |

## Reproduce

| Command | What it does | Needs | Output |
| --- | --- | --- | --- |
| `bash run.sh` | redraws from `data/` | CPU, seconds | `cat-main.svg`, `.png` |
| `bash run.sh report` | downloads the saved answers, rebuilds `data/`, redraws | CPU, minutes; HF `fig2_cat_main/outputs/` (24 MB) | `data/`, the figure |
| `bash run.sh all` | downloads the student and inputs, runs `run.py` then `refit.py all`, then report | one 24 GB GPU: a few hours for `run.py`, about 22 GPU-hours for `refit.py` (its steps can be split across GPUs, see Appendix A); HF `shared/cat_student/` (97 MB) | `experiment/evaluation/`, `experiment/refit/`, then the above |

`--smoke` on either script runs it at toy size on Qwen2.5-0.5B with a random LoRA standing in for the student (CPU,
minutes; run `python ../../scripts/restore_inputs.py fig2_cat_main --all` first). GSM8K: `run.py --gsm8k`,
`refit.py gsm8k NAME`. Model: Qwen/Qwen2.5-7B-Instruct @ `a09a35458c702b33eeacc393d103063234e8bc28`. The cat student
and the mean-difference method are Blank et al.'s ([steering-vector-distillation](https://github.com/agu18dec/steering-vector-distillation)).
