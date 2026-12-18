#!/bin/bash
# Figure 2: the subliminal cat student vs Blank et al.'s mean-difference vector vs the logit-matching header vector.
# The same experiment (experiment/run.py, experiment/refit.py) also produces Appendix A (../figA_cat_placement_loss).
#
#   bash run.sh          plot from data/ (default)
#   bash run.sh report   CPU: download the saved answers (HF fig2_cat_main/outputs/), rebuild data/, plot
#   bash run.sh all      GPU: download the student and inputs (HF shared/cat_student/), run the experiment
#                        (run.py: base, student, mean difference and its calibration, a few hours on one 24 GB GPU;
#                        refit.py: the header vector and Appendix A's other fitted vectors, ~22 GPU-hours), rebuild
#                        data/, plot
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-plot}; shift || true                                  # anything after the mode goes to experiment/run.py
case $MODE in plot|report|all) ;; *) echo "usage: bash run.sh [plot|report|all]" >&2; exit 2;; esac
if [ "$MODE" = all ]; then
  python ../../scripts/restore_inputs.py fig2_cat_main --all   # -> experiment/inputs/ (skips files already present)
  python experiment/run.py --calibrate --only base student v_student "$@"   # -> experiment/evaluation/ (+ calibration)
  python experiment/refit.py all                                # -> experiment/refit/ (the header vector: header_all_logit_A)
  python report.py fig2                                         # -> data/leakage.csv, data/summary.json
elif [ "$MODE" = report ]; then
  python ../../scripts/restore_inputs.py fig2_cat_main          # -> experiment/blog_run/evaluation/
  python report.py fig2 experiment/blog_run/evaluation
fi
python plot.py                                                  # -> cat-main.svg, cat-main.png
