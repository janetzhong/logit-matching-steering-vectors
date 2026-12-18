#!/bin/bash
# Figure 4: raccoon preference by loss, soft-label temperature and which logits are matched (five seeds per arm).
#
#   bash run.sh          plot from data/figure_data.json (default)
#   bash run.sh report   CPU: download the per-vector evaluations (HF fig4_loss_temperature/outputs/eval/), rebuild
#                        data/figure_data.json, plot
#   bash run.sh all      GPU: download the teacher's number lists (HF fig4_loss_temperature/inputs/), fit and score every
#                        arm x seed (experiment/run.py; ~22 GPU-hours on RTX 4090s; split with --arms / --seeds to use
#                        several GPUs), rebuild data/, plot
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-plot}; shift || true                                  # anything after the mode goes to experiment/run.py
case $MODE in plot|report|all) ;; *) echo "usage: bash run.sh [plot|report|all]" >&2; exit 2;; esac
if [ "$MODE" = all ]; then
  python ../../scripts/restore_inputs.py fig4_loss_temperature --all   # -> experiment/inputs/dataset.json
  python experiment/run.py "$@"                                           # -> experiment/outputs/eval/
  python report.py                                                     # -> data/figure_data.json
elif [ "$MODE" = report ]; then
  python ../../scripts/restore_inputs.py fig4_loss_temperature         # -> experiment/blog_run/eval/
  python report.py experiment/blog_run/eval
fi
python plot.py                                                         # -> loss-temperature-min.svg, .png
python plot_runs.py                                                    # -> temperature-runs-min.svg, .png (Appendix C)
