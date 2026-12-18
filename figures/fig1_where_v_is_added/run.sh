#!/bin/bash
# Figure 1: how the steering vector is made and where it is added (a diagram, no data): bash run.sh [plot]
set -euo pipefail
cd "$(dirname "$0")"
python plot.py   # -> where-all-token.svg, where-header.svg
