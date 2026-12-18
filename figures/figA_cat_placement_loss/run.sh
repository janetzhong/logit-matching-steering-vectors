#!/bin/bash
# Appendix A: the subliminal cat student. Where the vector goes (header vs every token, all layers vs one), which loss
# (logit vs text matching), and where the loss is computed (last prompt token vs the student's answers). Same
# experiment as Figure 2: ../fig2_cat_main/experiment/run.py (reference bars) and refit.py (every fitted vector).
#
#   bash run.sh          plot from data/ (default)
#   bash run.sh report   CPU: download the saved answers (HF fig2_cat_main/outputs/), rebuild data/, plot
#   bash run.sh all      GPU: as Figure 2's `run.sh all` (one run produces both figures), then report and plot
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-plot}; shift || true                                  # anything after the mode goes to experiment/run.py
case $MODE in plot|report|all) ;; *) echo "usage: bash run.sh [plot|report|all]" >&2; exit 2;; esac
EXP=../fig2_cat_main
if [ "$MODE" = all ]; then
  python ../../scripts/restore_inputs.py figA_cat_placement_loss --all
  python $EXP/experiment/run.py --calibrate --only base student v_student "$@"   # reference bars; skips done steps
  python $EXP/report.py figA                                    # -> data/leakage.csv (reference bars)
  python $EXP/experiment/refit.py all                           # the refit: prompt- vs answer-fitted (~20 GPU-hours)
  python $EXP/report_refit.py                                   # -> data/refit_*.csv
elif [ "$MODE" = report ]; then
  python ../../scripts/restore_inputs.py figA_cat_placement_loss   # -> $EXP/experiment/blog_run/evaluation/
  python $EXP/report.py figA $EXP/experiment/blog_run/evaluation
  python $EXP/report_refit.py $EXP/experiment/blog_run/evaluation/refit
fi
python plot.py                                                  # -> cat-placement-loss.svg, .png
