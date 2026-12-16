#!/usr/bin/env bash
# LowKey strength calibration: mean PSNR-HVS-M on a fixed train subset (every 40th image) vs PRISMA's 35.85 dB.
# Usage: bash lowkey_calib.sh 0.05 0.02 0.01 0.005 0      (env: ITERS=50, WORKERS=7, GPUS="0 1", GPU=1)
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
DATA=$HOME/PRISMA/PRISMA_data; RUNS=$HOME/PRISMA/runs; LK=$HOME/PRISMA/lowkey_src
CAL=$RUNS/calib; WORKERS=${WORKERS:-7}; GPUS=(${GPUS:-0 1}); GPU=${GPU:-1}; ITERS=${ITERS:-50}
mkdir -p "$CAL"
if [ ! -f "$CAL/clean/.done" ]; then
python - "$DATA/train" "$CAL/clean" <<'PY'
import os, sys
src, dst = sys.argv[1:3]
items = [(c, f) for c in sorted(os.listdir(src)) if os.path.isdir(os.path.join(src, c))
         for f in sorted(os.listdir(os.path.join(src, c))) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
sel = items[::40]
for c, f in sel:
    os.makedirs(os.path.join(dst, c), exist_ok=True)
    l = os.path.join(dst, c, f)
    if not os.path.lexists(l): os.symlink(os.path.join(src, c, f), l)
open(os.path.join(dst, '.done'), 'w').close(); print(f'calib subset: {len(sel)} images')
PY
fi
NC=$(find -L "$CAL/clean" -type f ! -name '.done' | wc -l)
for cs in "$@"; do
  D=$CAL/lowkey_c${cs}_i${ITERS}
  if [ ! -f "$D/metrics.json" ]; then
    echo "[$(date +%T)] lowkey c_sim=$cs n_iters=$ITERS on $NC images ($WORKERS workers)"
    for i in $(seq 0 $((WORKERS-1))); do
      g=${GPUS[$(( i % ${#GPUS[@]} ))]}
      CUDA_VISIBLE_DEVICES=$g python -W ignore lowkey_protect.py --src "$CAL/clean" --dst "$D" --supp "$LK/supp material" \
        --models "$LK/models" --shard $i --nshards $WORKERS --c_sim $cs --n_iters $ITERS > "$D.s$i.log" 2>&1 &
    done
    wait
    N=$(find "$D" -name '*.png' ! -name '*.tmp.png' | wc -l)
    [ "$N" -eq "$NC" ] || { echo "!! $N/$NC images for c_sim=$cs; see $D.s*.log"; exit 1; }
    python metrics.py --clean "$CAL/clean" --prot "$D" --out "$D/metrics.json" --device cuda:$GPU > "$D.metrics.log" 2>&1 \
      || { echo "!! metrics failed: $D.metrics.log"; exit 1; }
  fi
  python - "$D/metrics.json" "c_sim=$cs n_iters=$ITERS" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))['summary']
print(sys.argv[2], ' '.join(f'{k}={v["mean"]:.4g}' for k, v in s.items() if isinstance(v, dict)), flush=True)
PY
done
