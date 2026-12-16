#!/usr/bin/env bash
# Fawkes official modes on the 100-image calibration subset, then calib_select.py.  Usage: bash fawkes_calib.sh mid high
set -uo pipefail
cd "$(dirname "$0")"
RUNS=$HOME/PRISMA/runs; CAL=$RUNS/calib; NP=$(nproc); W=${W:-10}; TH=$(( NP / W )); [ $TH -lt 1 ] && TH=1
FAWKES_BIN=${FAWKES_BIN:-$(conda info --base 2>/dev/null)/envs/fawkes/bin/fawkes}; GPU=${GPU:-1}
[ -x "$FAWKES_BIN" ] || { echo "!! no fawkes at $FAWKES_BIN"; exit 1; }
[ -f "$CAL/clean/.done" ] || { echo "!! calibration subset missing"; exit 1; }
# low = subset of the existing full low run
if [ ! -f "$CAL/fawkes_low/metrics.json" ]; then
python - "$CAL/clean" "$RUNS/prot_fawkes/train" "$CAL/fawkes_low" <<'PY'
import os, sys
cl, src, dst = sys.argv[1:4]
for c in os.listdir(cl):
    if not os.path.isdir(os.path.join(cl, c)): continue
    os.makedirs(os.path.join(dst, c), exist_ok=True)
    for f in os.listdir(os.path.join(cl, c)):
        s = os.path.splitext(f)[0] + '.png'; l = os.path.join(dst, c, s)
        if not os.path.lexists(l): os.symlink(os.path.join(src, c, s), l)
PY
python metrics.py --clean "$CAL/clean" --prot "$CAL/fawkes_low" --out "$CAL/fawkes_low/metrics.json" --device cuda:$GPU >/dev/null 2>&1 \
  || { echo "!! metrics failed for low"; exit 1; }
echo "[$(date +%T)] fawkes low (subset of full run) measured"
fi
run_shard () { local sd=$1; [ -f "$sd/.done" ] && return 0; rm -f "$sd"/*_cloaked.png
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$TH TF_NUM_INTRAOP_THREADS=$TH TF_NUM_INTEROP_THREADS=2 TF_CPP_MIN_LOG_LEVEL=3 \
  "$FAWKES_BIN" -d "$sd" -m "$MODE" --batch-size 10 >"$sd/.log" 2>&1 && touch "$sd/.done" || echo "!! $(basename $sd) failed (see $sd/.log)"; }
export -f run_shard; export TH FAWKES_BIN
for MODE in "$@"; do
  export MODE; D=$CAL/fawkes_$MODE; WK=$CAL/_fw_$MODE
  if [ ! -f "$D/metrics.json" ]; then
    python - "$CAL/clean" "$WK" <<'PY'
import os, sys
cl, wk = sys.argv[1:3]
items = sorted((c, f) for c in os.listdir(cl) if os.path.isdir(os.path.join(cl, c)) for f in os.listdir(os.path.join(cl, c)))
for i in range(0, len(items), 10):
    sd = os.path.join(wk, f'shard_{i // 10:02d}'); os.makedirs(sd, exist_ok=True)
    for c, f in items[i:i + 10]:
        l = os.path.join(sd, f'{c}__{f}')
        if not os.path.lexists(l): os.symlink(os.path.realpath(os.path.join(cl, c, f)), l)
PY
    echo "[$(date +%T)] fawkes $MODE on 100 images ($W processes x $TH threads, CPU)"
    T0=$(date +%s)
    ls -d "$WK"/shard_* | xargs -P "$W" -I{} bash -c 'run_shard {}' &
    XP=$!
    while kill -0 $XP 2>/dev/null; do sleep 30
      echo "[$(date +%T)] fawkes $MODE: $(find "$WK" -name '*_cloaked.png' | wc -l)/100 cloaked, $(( ($(date +%s)-T0)/60 )) min"; done
    wait $XP
    [ "$(find "$WK" -name .done | wc -l)" -eq "$(ls -d "$WK"/shard_* | wc -l)" ] || { echo "!! unfinished shards; rerun to resume"; exit 1; }
    python - "$CAL/clean" "$WK" "$D" <<'PY'
import os, re, sys, shutil
from PIL import Image
cl, wk, dst = sys.argv[1:4]; idx = {}
for sd in os.listdir(wk):
    p = os.path.join(wk, sd)
    if sd.startswith('shard_'):
        for f in os.listdir(p):
            m = re.match(r'(.+?)(_(?:low|mid|high))?_cloaked\.png$', f)
            if m: idx[m.group(1)] = os.path.join(p, f)
nf = 0
for c in os.listdir(cl):
    if not os.path.isdir(os.path.join(cl, c)): continue
    os.makedirs(os.path.join(dst, c), exist_ok=True)
    for f in os.listdir(os.path.join(cl, c)):
        st = os.path.splitext(f)[0]; out = os.path.join(dst, c, st + '.png'); h = idx.get(f'{c}__{st}')
        if h: shutil.copyfile(h, out)
        else: Image.open(os.path.join(cl, c, f)).convert('RGB').save(out); nf += 1
print(f'assembled {dst}: no-face fallbacks {nf}')
PY
    python metrics.py --clean "$CAL/clean" --prot "$D" --out "$D/metrics.json" --device cuda:$GPU >/dev/null 2>&1 \
      || { echo "!! metrics failed for $MODE"; exit 1; }
    echo "[$(date +%T)] fawkes $MODE done"
  fi
done
python calib_select.py
