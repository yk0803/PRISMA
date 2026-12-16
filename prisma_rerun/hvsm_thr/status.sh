#!/usr/bin/env bash
OUT=/home/younas/PRISMA/runs/hvsm_thr
while true; do
  clear; date; echo "done: $(ls "$OUT/state" 2>/dev/null | grep -c '\.done$')"
  for f in $(ls -t "$OUT"/logs/*.log 2>/dev/null | grep -v '/run.log$' | head -4); do echo "== $f"; tail -n 2 "$f"; done
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null
  sleep 15
done
