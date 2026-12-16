#!/usr/bin/env bash
set -euo pipefail
D=/home/younas/PRISMA/prisma_rerun/abl_thr; OUT=/home/younas/PRISMA/runs/abl_thr
mkdir -p "$OUT/logs"
tmux has-session -t ablthr 2>/dev/null && { echo "!! tmux session ablthr already exists"; exit 1; }
tmux new-session -d -s ablthr "GPU=${GPU:-1} PAR=${PAR:-3} bash $D/run.sh 2>&1 | tee -a $OUT/logs/run.log; sleep 3; tmux kill-session -t ablthr"
tmux split-window -h -t ablthr "bash $D/status.sh"
tmux select-pane -t ablthr:0.0
echo "== started: tmux attach -t ablthr   (log $OUT/logs/run.log)"
