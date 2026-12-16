#!/usr/bin/env bash
# usage: bash run_split.sh NAME 'command ...'   (rerun with NAME only to re-attach)
N=$1; shift; D=$HOME/PRISMA/runs/jobs; mkdir -p "$D"; LOG=$D/$N.log; SUM=$D/$N.summary; R=$D/$N.run
if ! tmux has-session -t "$N" 2>/dev/null; then
  [ $# -gt 0 ] || { echo "no job named $N running"; [ -f "$SUM" ] && cat "$SUM"; exit 0; }
  rm -f "$SUM"
  { echo '#!/usr/bin/env bash'; echo "cd $HOME/PRISMA/prisma_rerun"
    printf '( %s ) 2>&1 | tee %q; rc=${PIPESTATUS[0]}\n' "$*" "$LOG"
    printf '{ echo "*****"; echo "PRINT FOR ME: %s (exit $rc)"; echo "*****"; tail -n 60 %q; echo "*****"; } > %q\n' "$N" "$LOG" "$SUM"
    printf 'tmux kill-session -t %q\n' "$N"; } > "$R"
  tmux new-session -d -s "$N" -x 240 -y 55 "bash $R"
  tmux split-window -h -t "$N" -l 45% "bash $HOME/PRISMA/prisma_rerun/monitor.sh"
  tmux select-pane -t "$N:0.0"
fi
if [ -n "${TMUX:-}" ]; then
  tmux set -t "$N" detach-on-destroy previous 2>/dev/null || tmux set -t "$N" detach-on-destroy off
  tmux switch-client -t "$N"
  while tmux has-session -t "$N" 2>/dev/null; do sleep 5; done
else
  tmux attach -t "$N"
fi
if [ -f "$SUM" ]; then cat "$SUM"; else echo "detached, still running. Re-attach: bash ~/PRISMA/prisma_rerun/run_split.sh $N"; fi
