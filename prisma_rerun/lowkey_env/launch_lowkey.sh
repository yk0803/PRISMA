#!/usr/bin/env bash
# bash ~/PRISMA/prisma_rerun/lowkey_env/launch_lowkey_env.sh     env: GPUS="0 1" (LowKey workers), WORKERS=6, GA=1, GB=0 (victim lanes)
KIT=$(cd "$(dirname "$0")" && pwd); LF=$HOME/PRISMA/runs/final/lowkey_final; PY=$HOME/miniconda3/bin/python; mkdir -p "$LF/logs" "$LF/state"
tmux has-session -t lowkey_env 2>/dev/null && { echo "!! tmux session lowkey_env exists (tmux attach -t lowkey_env)"; exit 1; }
rm -f "$LF/STAGE_LOWKEY_FINISHED"
tmux new -d -s lowkey_env "GPUS='${GPUS:-0 1}' WORKERS=${WORKERS:-6} GA=${GA:-1} GB=${GB:-0} bash $KIT/run_lowkey_env.sh 2>&1 | tee -a $LF/logs/run_lowkey_env.log; echo '== done; window closes in 10 min'; sleep 600; tmux kill-session -t lowkey_env"
tmux split-window -t lowkey_env -h "$PY $(dirname "$KIT")/audit/status.py $LF LOWKEY"
echo "== started: tmux attach -t lowkey_env   (summary: $HOME/PRISMA/runs/final/SUMMARY.txt)"
