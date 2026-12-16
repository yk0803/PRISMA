#!/usr/bin/env bash
LOG=/home/younas/PRISMA/runs/final/lowkey_final/extra/logs
while true; do
  clear; date; ls -1 /home/younas/PRISMA/runs/final/lowkey_final/extra/state 2>/dev/null | tr '\n' ' '; echo
  f=$(ls -t "$LOG"/*.log 2>/dev/null | grep -v '/run.log$' | head -1); [ -n "$f" ] && { echo "== $f"; tail -n 15 "$f"; }
  sleep 15
done
