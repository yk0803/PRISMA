#!/usr/bin/env bash
set -euo pipefail
D=/home/younas/PRISMA/prisma_rerun/audit_mom; OUT=/home/younas/PRISMA/runs/audit_mom
mkdir -p "$OUT/logs"
tmux has-session -t auditmom 2>/dev/null && { echo "!! tmux session auditmom already exists"; exit 1; }
tmux new-session -d -s auditmom "GPU=${GPU:-1} PAR=${PAR:-3} bash $D/run.sh 2>&1 | tee -a $OUT/logs/run.log; sleep 3; tmux kill-session -t auditmom"
tmux split-window -h -t auditmom "bash $D/status.sh"
tmux select-pane -t auditmom:0.0
echo "== started: tmux attach -t auditmom   (log $OUT/logs/run.log)"
