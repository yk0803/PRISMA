#!/usr/bin/env bash
# Momentum audit:  bash ~/PRISMA/prisma_rerun/audit/launch_m.sh
#   DEV=cuda:0 (default, nvtop "Device 1");  DEV2=cuda:1 runs lane B on the second GPU in parallel;  NS=3 shards per GPU
set -u
AUD=$(cd "$(dirname "$0")" && pwd); A=$HOME/PRISMA/runs/audit; PY=$HOME/miniconda3/bin/python
mkdir -p "$A/logs" "$A/state"
tmux has-session -t audit 2>/dev/null && { echo "!! tmux session 'audit' already exists (tmux attach -t audit)"; exit 1; }
rm -f "$A/STAGE_M_FINISHED"
tmux new -d -s audit "DEV=${DEV:-cuda:0} DEV2=${DEV2:-} NS=${NS:-3} bash $AUD/m_run.sh 2>&1 | tee -a $A/logs/stage_M.log; touch $A/STAGE_M_FINISHED; sleep 130; tmux kill-session -t audit"
tmux split-window -t audit -h "$PY $AUD/status.py $A M"
tmux split-window -t audit -v "nvtop || watch -n 5 nvidia-smi"
echo "== momentum audit started: tmux attach -t audit   (report: $A/REPORT_M.txt)"
