#!/usr/bin/env bash
# bash ~/PRISMA/prisma_rerun/audit/launch.sh A    (stage A: read-only audit + unit tests + reproduction)
# bash ~/PRISMA/prisma_rerun/audit/launch.sh B    (stage B: reruns for the evaluation audit)
# DEV=cuda:1 bash .../launch.sh A                 to use the other GPU
set -u
STAGE=${1:?usage: launch.sh A|B}
AUD=$(cd "$(dirname "$0")" && pwd); A=$HOME/PRISMA/runs/audit; PY=$HOME/miniconda3/bin/python
mkdir -p "$A/logs"
tmux has-session -t audit 2>/dev/null && { echo "!! tmux session 'audit' already exists (tmux attach -t audit)"; exit 1; }
rm -f "$A/STAGE_${STAGE}_FINISHED"
tmux new -d -s audit "DEV=${DEV:-cuda:0} bash $AUD/run_stage.sh $STAGE 2>&1 | tee -a $A/logs/stage_$STAGE.log; touch $A/STAGE_${STAGE}_FINISHED; sleep 130; tmux kill-session -t audit"
tmux split-window -t audit -h "$PY $AUD/status.py $A $STAGE"
echo "== audit stage $STAGE started: tmux attach -t audit   (report: $A/REPORT_$STAGE.txt)"
