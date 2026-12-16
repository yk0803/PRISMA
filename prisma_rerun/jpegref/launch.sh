#!/usr/bin/env bash
set -euo pipefail
D=/home/younas/PRISMA/prisma_rerun/jpegref
OUT=/home/younas/PRISMA/runs/final/jpeg_ref
mkdir -p "$OUT/logs"
tmux has-session -t jpegref 2>/dev/null && { echo "!! tmux session jpegref already exists"; exit 1; }
tmux new-session -d -s jpegref "GPU=${GPU:-1} bash $D/run.sh 2>&1 | tee -a $OUT/logs/run.log; sleep 3; tmux kill-session -t jpegref"
tmux split-window -h -t jpegref "bash $D/status.sh"
tmux select-pane -t jpegref:0.0
echo "== started: tmux attach -t jpegref   (log $OUT/logs/run.log)"
