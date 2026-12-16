#!/usr/bin/env bash
set -euo pipefail
D=/home/younas/PRISMA/prisma_rerun/extra; OUT=/home/younas/PRISMA/runs/final/lowkey_final/extra
mkdir -p "$OUT/logs"
tmux has-session -t extra 2>/dev/null && { echo "!! tmux session extra already exists"; exit 1; }
tmux new-session -d -s extra "GPU=${GPU:-1} bash $D/run.sh 2>&1 | tee -a $OUT/logs/run.log; sleep 3; tmux kill-session -t extra"
tmux split-window -h -t extra "bash $D/status.sh"
tmux select-pane -t extra:0.0
echo "== started: tmux attach -t extra   (log $OUT/logs/run.log)"
