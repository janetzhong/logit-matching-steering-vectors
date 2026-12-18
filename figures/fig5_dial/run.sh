#!/bin/bash
# Figures 5 and 6: how the penalised vector is fitted (a diagram), and a dial between the logit-matching vector and the same fit with an animal penalty (raccoon teacher).
#
#   bash run.sh          plot from data/ (default)
#   bash run.sh report   CPU: download the per-prompt scores (HF fig5_dial/experiment_cache/), rebuild data/, plot
#   bash run.sh all      GPU: fit both ends of the dial and score every point (experiment/run.py; one 24 GB GPU,
#                        a few hours), rebuild data/, plot
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-plot}; shift || true                                  # anything after the mode goes to experiment/run.py
case $MODE in plot|report|all) ;; *) echo "usage: bash run.sh [plot|report|all]" >&2; exit 2;; esac
if [ "$MODE" = all ]; then
  python experiment/run.py "$@"                                    # -> experiment/outputs/
  python report.py                                              # -> data/dial.csv, data/gsm8k.csv
elif [ "$MODE" = report ]; then
  python ../../scripts/restore_inputs.py fig5_dial              # -> experiment/blog_run/
  python report.py experiment/blog_run
fi
python plot_penalty_diagram.py                                  # -> penalty-diagram.svg (Figure 5)
python plot.py                                                  # -> dial-min.svg, dial-min.png (Figure 6)
