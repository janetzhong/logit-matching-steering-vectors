#!/bin/bash
# Appendix B: AxBench overall score of each steering method (Gemma-2-2B-it; 30 test concepts, Concept500 ids 100-129).
#
#   bash run.sh          plot from data/test_scores.csv (default)
#   bash run.sh report   CPU: download the judged generations (HF figB_axbench/experiment_cache/), rebuild
#                        data/test_scores.csv, plot
#   bash run.sh all      GPU + paid judge: every bar's data, fit, generation and gpt-4o-mini judging on the test concepts
#                        (steps below), then report and plot. Needs one 24 GB GPU, access to the gated google/gemma-2-2b-it,
#                        OPENROUTER_API_KEY, git and uv. Each step reuses what is already in the cache.
#
# The setting of each bar was chosen on dev concepts beforehand (experiment/selection/); the dev sweeps are not rerun.
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-plot}
case $MODE in plot|report|all) ;; *) echo "usage: bash run.sh [plot|report|all]" >&2; exit 2;; esac
# The experiment cache: $AXBENCH_CACHE, else $CACHE_BASE/axbench, else cache/axbench in this repository (git-ignored).
CACHE=${AXBENCH_CACHE:-${CACHE_BASE:-$(cd ../.. && pwd)/cache}/axbench}
M="python -u experiment/methods.py"
judge() { $M --judge "$@" --split test; }      # paid: gpt-4o-mini via OpenRouter, capped at $21 over the cost ledger

if [ "$MODE" = all ]; then
  python ../../scripts/restore_inputs.py figB_axbench --all --cache-dir "$CACHE"   # the steering prompts used for the figure
  bash experiment/run_prosv_scripts.sh setup        # PrOSV's repository at e4ca11e and its venv, in the cache
  # 1. Inputs: steering prompts for concepts 0-129 (only missing ones are written), teacher and base answers to the
  #    72 training instructions per concept, x2 / x3 amplified-teacher answers; the base and prompted-teacher bars
  JUDGE_BUDGET_USD=21 python -u experiment/prosv_reference.py --prompts 130
  $M --data test
  $M --amp-data 2 3 --split test
  $M --infer base --split test
  bash experiment/run_prosv_scripts.sh infer_prompt
  bash experiment/run_prosv_scripts.sh judge "$CACHE/prosv_reference/generations/test/prompt"
  # 2. Soft-label and text matching (x1), PrOSV (SimPO on x2 pairs, x1.5)
  for c in kl3_text3_header_lr0.1 ce_text3_header_lr0.1 prosv_simpo_amp2_lrx0.3; do $M --fit $c --split test; done
  $M --infer kl3_text3_header_lr0.1 ce_text3_header_lr0.1 --split test --scales 1
  $M --infer prosv_simpo_amp2_lrx0.3 --split test --scales 1.5
  judge base kl3_text3_header_lr0.1@x1 ce_text3_header_lr0.1@x1 prosv_simpo_amp2_lrx0.3@x1.5
  # 3. Answer-contrast mean (factor 8)
  python -u experiment/final_table.py --mean test
  $M --infer mean3 --split test --scales 8
  judge mean3@f8
  # 4. RePS (factor 16)
  $M --fit reps_amp3 --split test
  $M --infer reps_amp3 --split test --scales 16
  judge reps_amp3@f16
  # 5. The x3 amplified prompted teacher (no vector)
  python -u experiment/final_table.py --prompt-amp3 test
  judge prompt_amp3
  # 6. Logit matching (learning rate 0.03, x1.5)
  $M --fit logit3_text3_header_lr0.03 --split test
  $M --infer logit3_text3_header_lr0.03 --split test --scales 1.5
  judge logit3_text3_header_lr0.03@x1.5
  # 7. Prompt-contrast mean (Blank et al., x1)
  python -u experiment/prompt_contrast_mean.py --extract test
  python -u experiment/prompt_contrast_mean.py --infer test --scales 1
  judge blank10@x1
  # 8. All-token ablation: logit matching (lr 0.3, x1.5) and text matching (lr 0.03, x1) added at every token
  for c in logit3_text3_all_lr0.3 ce_text3_all_lr0.03; do $M --fit $c --split test; done
  $M --infer logit3_text3_all_lr0.3 --split test --scales 1.5
  $M --infer ce_text3_all_lr0.03 --split test --scales 1
  judge logit3_text3_all_lr0.3@x1.5 ce_text3_all_lr0.03@x1
elif [ "$MODE" = report ]; then
  python ../../scripts/restore_inputs.py figB_axbench --cache-dir "$CACHE"
fi
if [ "$MODE" != plot ]; then
  python experiment/final_table.py --report          # -> data/test_scores.csv
fi
python plot.py                                      # -> axbench-min.svg, .png
