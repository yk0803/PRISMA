#!/usr/bin/env bash
set -euo pipefail
D=/home/younas/PRISMA/prisma_rerun/fig1
OUT=/home/younas/PRISMA/runs/final/fig1_dedup
mkdir -p "$OUT/logs"
tmux has-session -t fig1 2>/dev/null && { echo "!! tmux session fig1 already exists"; exit 1; }
tmux new-session -d -s fig1 "GPU=${GPU:-1} bash $D/run.sh 2>&1 | tee -a $OUT/logs/run.log; sleep 3; tmux kill-session -t fig1"
tmux split-window -h -t fig1 "bash $D/status.sh"
tmux select-pane -t fig1:0.0
echo "== started: tmux attach -t fig1   (log $OUT/logs/run.log)"
