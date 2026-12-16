#!/usr/bin/env bash
while true; do
  clear; echo "== GPUs  $(date +%T)"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv,noheader
  declare -A IDX; while IFS=', ' read -r i u; do IDX[$u]=$i; done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
  echo; echo "== my GPU processes: gpu pid mem cmd"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | while IFS=', ' read -r u p m mu; do
    [ "$(ps -o user= -p "$p" 2>/dev/null)" = "$USER" ] && echo "gpu${IDX[$u]}  $p  $m$mu  $(ps -o args= -p "$p" | cut -c1-28)"; done
  echo; echo "== my top CPU processes"; ps -u "$USER" -o pid,pcpu,rss,etime,args --sort=-pcpu | head -12 | cut -c1-70
  sleep 5
done
