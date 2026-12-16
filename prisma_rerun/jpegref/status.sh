#!/usr/bin/env bash
LOG=/home/younas/PRISMA/runs/final/jpeg_ref/logs
while true; do
  clear; date; ls -1 /home/younas/PRISMA/runs/final/jpeg_ref/state 2>/dev/null | tr '\n' ' '; echo
  for f in $(ls -t "$LOG"/*.log 2>/dev/null | grep -v '/run.log$' | head -4); do echo "== $f"; tail -n 4 "$f"; done
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null
  sleep 15
done
