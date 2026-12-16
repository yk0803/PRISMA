#!/usr/bin/env bash
set -euo pipefail
D=/home/younas/PRISMA/prisma_rerun/hvsm_thr; OUT=/home/younas/PRISMA/runs/hvsm_thr
mkdir -p "$OUT/logs"
tmux has-session -t hvsmthr 2>/dev/null && { echo "!! tmux session hvsmthr already exists"; exit 1; }
tmux new-session -d -s hvsmthr "GPU=${GPU:-1} NS=${NS:-3} bash $D/run.sh 2>&1 | tee -a $OUT/logs/run.log; sleep 3; tmux kill-session -t hvsmthr"
tmux split-window -h -t hvsmthr "bash $D/status.sh"
tmux select-pane -t hvsmthr:0.0
echo "== started: tmux attach -t hvsmthr   (log $OUT/logs/run.log)"
