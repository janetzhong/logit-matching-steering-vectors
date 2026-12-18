#!/bin/bash
# Figure 3: five animal preferences: the prompted teacher, Blank et al.'s mean-difference vector and the logit-matching
# header vector.
#
#   bash run.sh          plot from data/ (default; `report` does the same: the GPU run writes data/ directly)
#   bash run.sh all      GPU: run the experiment (experiment/run.py; one 24 GB GPU, several hours), then plot
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-plot}; shift || true                                  # anything after the mode goes to experiment/run.py
case $MODE in plot|report|all) ;; *) echo "usage: bash run.sh [plot|report|all]" >&2; exit 2;; esac
[ "$MODE" = all ] && python experiment/run.py "$@"                # -> data/sweep_mean_difference.csv, sweep_logit_matching.csv, teacher_reference.csv
python plot.py                                                  # -> animals-min.svg, animals-min.png
