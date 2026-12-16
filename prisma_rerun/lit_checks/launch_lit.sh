#!/usr/bin/env bash
# bash ~/PRISMA/prisma_rerun/lit_checks/launch_lit.sh     (DEV=cuda:0 default; DEV2=cuda:1 for a second lane; NS shards per protection)
set -u
LC=$(cd "$(dirname "$0")" && pwd); L=$HOME/PRISMA/runs/lit_checks; PY=$HOME/miniconda3/bin/python
mkdir -p "$L/logs" "$L/state"
tmux has-session -t lit 2>/dev/null && { echo "!! tmux session 'lit' already exists (tmux attach -t lit)"; exit 1; }
rm -f "$L/STAGE_L_FINISHED"
tmux new -d -s lit "DEV=${DEV:-cuda:0} DEV2=${DEV2:-} NS=${NS:-2} bash $LC/run_lit.sh 2>&1 | tee -a $L/logs/run_lit.log; touch $L/STAGE_L_FINISHED; sleep 130; tmux kill-session -t lit"
tmux split-window -t lit -h "$PY $(dirname "$LC")/audit/status.py $L L"
echo "== started: tmux attach -t lit   (summary: $L/SUMMARY.txt)"
