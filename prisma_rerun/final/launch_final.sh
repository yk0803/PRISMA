#!/usr/bin/env bash
# bash ~/PRISMA/prisma_rerun/final/launch_final.sh    (GPU=1 = nvtop Device 2)
FC=$(cd "$(dirname "$0")" && pwd); F=$HOME/PRISMA/runs/final; PY=$HOME/miniconda3/bin/python; mkdir -p "$F/logs" "$F/state"
tmux has-session -t final 2>/dev/null && { echo "!! tmux session final exists (tmux attach -t final)"; exit 1; }
rm -f "$F/STAGE_F_FINISHED"
tmux new -d -s final "GPU=${GPU:-0} bash $FC/run_final.sh 2>&1 | tee -a $F/logs/run_final.log; echo '== done, this window closes in 10 min'; sleep 600; tmux kill-session -t final"
tmux split-window -t final -h "$PY $(dirname "$FC")/audit/status.py $F F"
echo "== started: tmux attach -t final   (summary: $F/SUMMARY.txt)"
