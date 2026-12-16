#!/usr/bin/env bash
# No-momentum ablation at equal imperceptibility: calibrate alpha (x8..x64 of 2/255) on 96 images,
# pick the smallest with <5% of images stopped by the 1000-step cap, then full run + val + quality + ConvNeXt victim.
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
R=$HOME/PRISMA/runs; D=$HOME/PRISMA/PRISMA_data; M=$HOME/PRISMA/minors.txt
LOG=$R/logs/nomom_fair; mkdir -p "$LOG"
SUR=$R/surrogate/model.pt; TG=$R/targets_ntic2.pth
PA="--mode corrected --stop psnrhvsm --hvsm-thr 37.5"
NS=${NS:-2}; A0=0.00784313725; C=$R/calib_nomom
grep -q -- "--shard" protect.py || { echo "!! protect.py not patched"; exit 1; }
nimg () { find "$1" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l; }
unit () {
  local m=$1 g=$2; shift 2
  local n; n=$(basename "$(dirname "$m")")_$(basename "$m")
  [ -f "$m/.done" ] && { echo "[skip] $n"; return 0; }
  mkdir -p "$m"; echo ">> $(date +%H:%M) gpu$g START $n"
  stdbuf -oL -eL "$@" --device cuda:$g 2>&1 | stdbuf -oL tee "$LOG/$n.log" | sed -u "s/^/[$n g$g] /"
  if [ "${PIPESTATUS[0]}" -eq 0 ]; then touch "$m/.done"; echo ">> $(date +%H:%M) DONE $n"
  else echo "!! FAILED $n (see $LOG/$n.log)"; return 1; fi
}
sprot () {
  local dst=$1 src=$2; shift 2
  local n; n=$(basename "$(dirname "$dst")")_$(basename "$dst")
  [ -f "$dst/.done" ] && { echo "[skip] $n"; return 0; }
  mkdir -p "$dst"
  local tot=$((2 * NS)) i g pids=()
  echo ">> $(date +%H:%M) START $n in $tot shards"
  for ((i = 0; i < tot; i++)); do
    g=$((i % 2))
    ( stdbuf -oL -eL python protect.py --model "$SUR" --targets "$TG" --src "$src" --dst "$dst" $PA "$@" \
          --shard $i/$tot --device cuda:$g 2>&1 | stdbuf -oL tee "$LOG/${n}_s$i.log" | sed -u "s/^/[$n s$i g$g] /"
      exit "${PIPESTATUS[0]}" ) &
    pids+=($!)
  done
  local fail=0 p; for p in "${pids[@]}"; do wait "$p" || fail=1; done
  local a b; a=$(nimg "$src"); b=$(find "$dst" -name '*.png' | wc -l)
  if [ $fail -eq 0 ] && [ "$a" -eq "$b" ]; then touch "$dst/.done"; echo ">> $(date +%H:%M) DONE $n ($b/$a images)"
  else echo "!! FAILED $n (fail=$fail, $b/$a images)"; return 1; fi
}
echo "== run_nomom_fair.sh $(date)"
# 1) calibration
if [ ! -f "$C/choice.txt" ]; then
  i=0; pids=()
  for k in 8 16 32 64; do
    g=$((i % 2)); i=$((i + 1)); a=$(python -c "print($A0*$k)")
    [ -f "$C/a$k/.done" ] && { echo "[skip] calib x$k"; continue; }
    mkdir -p "$C/a$k"; echo ">> $(date +%H:%M) calib alpha x$k = $a on gpu$g"
    ( stdbuf -oL -eL python protect.py --model "$SUR" --targets "$TG" --src "$D/train" --dst "$C/a$k" $PA \
          --no-momentum --alpha "$a" --limit 96 --device cuda:$g 2>&1 | stdbuf -oL tee "$LOG/calib_a$k.log" | sed -u "s/^/[calib x$k g$g] /"
      [ "${PIPESTATUS[0]}" -eq 0 ] && touch "$C/a$k/.done" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  python - "$C" <<'PY'
import csv, glob, os, sys
C = sys.argv[1]; rows = []
for k in (8, 16, 32, 64):
    f = glob.glob(f'{C}/a{k}/_protect_log*.csv')
    r = [x for fn in f for x in csv.DictReader(open(fn))]
    if not r:
        print(f'x{k}: no log'); continue
    st = [int(x['steps']) for x in r]; hv = [float(x['psnr_hvsm_final']) for x in r]
    cap = sum(s >= 1000 for s in st) / len(st)
    rows.append((k, cap)); print(f'x{k:<3d} images {len(r):3d}  mean steps {sum(st)/len(st):7.1f}  capped {100*cap:5.1f}%  mean PSNR-HVS-M {sum(hv)/len(hv):.2f}')
ok = [k for k, c in rows if c < 0.05]
if not rows: sys.exit('!! calibration produced no logs')
k = min(ok) if ok else max(k for k, _ in rows)
print(f'chosen: alpha x{k}' + ('' if ok else '  (none under 5% capped: largest used)'))
open(f'{C}/choice.txt', 'w').write(str(k))
PY
  [ -f "$C/choice.txt" ] || { echo "!! calibration failed"; exit 1; }
fi
K=$(cat "$C/choice.txt"); AF=$(python -c "print($A0*$K)")
echo "== no-momentum alpha = x$K of 2/255 = $AF"
# 2) full run
P=$R/prot_hvsm_nomom_fair
sprot $P/train $D/train --no-momentum --alpha "$AF" &&
sprot $P/val   $D/val   --no-momentum --alpha "$AF" &&
{ unit $P/metrics 1 python metrics.py --clean $D/train --prot $P/train --out $P/metrics_train.json --workers 8
  unit $R/victim_hvsm_nomom_fair 0 python train_fr.py --arch convnext_base --train $P/train --val $P/val \
       --out $R/victim_hvsm_nomom_fair --probe clean_test=$D/test --probe prot_train=$P/train --subset "$M" --workers 4; }
{
  echo "*****  PRINT FOR ME  *****  $(date)"
  echo "alpha x$K = $AF"; cat "$LOG"/calib_summary.txt 2>/dev/null
  python - <<'PY'
import json, os, glob
R = os.path.expanduser('~/PRISMA/runs')
f = f'{R}/prot_hvsm_nomom_fair/metrics_train.json'
if os.path.isfile(f):
    s = json.load(open(f))['summary']
    print('quality', ' '.join(f'{k}={s[k]["mean"]:.3f}' for k in ('psnr_hvsm', 'ssim', 'lpips', 'mse', 'linf') if k in s))
f = f'{R}/victim_hvsm_nomom_fair/results.json'
if os.path.isfile(f):
    d = json.load(open(f)); d = d[-1] if isinstance(d, list) else d
    print('victim', ' '.join(f'{k}={d[k]:.2f}' for k in ('clean_test_acc', 'clean_test_acc_subset', 'prot_train_acc') if k in d))
for t in sorted(glob.glob(f'{R}/prot_hvsm_nomom_fair/train/_protect_summary*.txt')):
    print(os.path.basename(t), open(t).read().split('\n')[1])
PY
  echo "*****"
} 2>&1 | tee "$LOG/SUMMARY.txt"
echo "== run_nomom_fair.sh finished $(date)"
