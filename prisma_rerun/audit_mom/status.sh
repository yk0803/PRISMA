#!/usr/bin/env bash
OUT=/home/younas/PRISMA/runs/audit_mom
while true; do
  clear; date; echo "done: $(ls "$OUT/state" 2>/dev/null | grep -c '\.done$')"
  for f in $(ls -t "$OUT"/logs/P_*.log "$OUT"/logs/G_*.log 2>/dev/null | head -4); do echo "== $f"; tail -n 2 "$f"; done
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null
  sleep 15
done
