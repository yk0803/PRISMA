#!/usr/bin/env bash
# bash ~/PRISMA/prisma_rerun/lit_h/launch_h.sh      (GPU=0 default = nvtop Device 1; GPU=1 for Device 2)
HC=$(cd "$(dirname "$0")" && pwd); H=$HOME/PRISMA/runs/lit_checks/H; PY=$HOME/miniconda3/bin/python; mkdir -p "$H/logs" "$H/state"
tmux has-session -t litH 2>/dev/null && { echo "!! tmux session litH exists (tmux attach -t litH)"; exit 1; }
rm -f "$H/STAGE_H_FINISHED"
tmux new -d -s litH "GPU=${GPU:-0} bash $HC/run_h.sh 2>&1 | tee -a $H/logs/run_h.log; echo '== done, this window closes in 10 min'; sleep 600; tmux kill-session -t litH"
tmux split-window -t litH -h "$PY $(dirname "$HC")/audit/status.py $H H"
echo "== started: tmux attach -t litH   (summary: $H/SUMMARY.txt)"
