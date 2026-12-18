#!/bin/bash
# Redraw every blog figure from the committed data/ (CPU, no downloads):   bash make_all.sh
# Rebuild data/ from the HF dataset's raw outputs first (CPU):             bash make_all.sh report
set -euo pipefail
cd "$(dirname "$0")"
MODE=${1:-plot}
for run in figures/*/run.sh; do
  echo "== $(dirname "$run")"
  case $(basename "$(dirname "$run")") in
    fig1_*|fig3_*) bash "$run" plot ;;   # no report step: a diagram; sweep CSVs written by the GPU steps themselves
    *) bash "$run" "$MODE" ;;
  esac
done
