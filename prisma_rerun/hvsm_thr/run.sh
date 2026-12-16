#!/usr/bin/env bash
set -uo pipefail
export PYTHONUNBUFFERED=1
PY=/home/younas/miniconda3/bin/python
C=/home/younas/PRISMA/prisma_rerun
R=/home/younas/PRISMA/runs
DATA=/home/younas/PRISMA/PRISMA_data
M=/home/younas/PRISMA/minors.txt
OUT=$R/hvsm_thr; ST=$OUT/state; LOG=$OUT/logs; mkdir -p "$ST" "$LOG" "$OUT/metrics" "$OUT/preds"
GPU=${GPU:-1}; NS=${NS:-3}
SUR=$R/surrogate/model.pt; TG=$R/targets_ntic2.pth
THRS=${THRS:-"40.0 42.0"}
log () { echo ">> $(date '+%F %T') $*"; }
job () { local n=$1; shift
  [ -f "$ST/$n.done" ] && { echo "[skip] $n"; return 0; }
  log "START $n"
  ( cd "$C" && CUDA_VISIBLE_DEVICES=$GPU "$@" ) > "$LOG/$n.log" 2>&1; local rc=$?
  if [ $rc -eq 0 ]; then touch "$ST/$n.done"; log "DONE  $n"; else log "FAILED $n (exit $rc)"; tail -n 20 "$LOG/$n.log"; fi
  return $rc; }
nimg () { find -L "$1" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) ! -name '_*' | wc -l; }
for f in "$SUR" "$TG" "$C/protect.py" "$C/metrics.py" "$C/train_fr.py" "$C/settle/per_probe.py"; do [ -e "$f" ] || { echo "!! missing $f"; exit 1; }; done
# ---- 1. protection (NS resumable shards per split, both thresholds at once)
prot () { local t=$1 sp=$2 dst=$OUT/prot_$1/$2
  [ -f "$ST/prot_${t}_$sp.done" ] && { echo "[skip] prot_${t}_$sp"; return 0; }
  local i; for ((i = 0; i < NS; i++)); do
    job "prot_${t}_${sp}_s$i" "$PY" -W ignore protect.py --model "$SUR" --targets "$TG" --src "$DATA/$sp" --dst "$dst" \
        --mode corrected --stop psnrhvsm --hvsm-thr "$t" --shard $i/$NS --device cuda:0 & done
  wait
  local want got; want=$(nimg "$DATA/$sp"); got=$(find "$dst" -name '*.png' | wc -l)
  [ "$got" -eq "$want" ] && touch "$ST/prot_${t}_$sp.done" && log "prot_${t}_$sp complete: $got images" \
    || { echo "!! prot_${t}_$sp: $got/$want images"; return 1; }; }
fail=0
for t in $THRS; do ( prot $t train && prot $t val ) & done
for j in $(jobs -p); do wait $j || fail=1; done
[ $fail -eq 0 ] || { echo "!! protection incomplete; rerun launch.sh to resume"; exit 1; }
# ---- quality (native resolution), including the existing 37.5 dB set and the Fawkes low/min sets
qual () { job "metrics_$1" "$PY" -W ignore metrics.py --clean "$DATA/train" --prot "$2" --out "$OUT/metrics/$1.json" --device cuda:0 --workers 8; }
for t in $THRS; do qual "prisma_$t" "$OUT/prot_$t/train" || exit 1; done
qual prisma_37.5 "$R/prot_hvsm/train" || exit 1
echo "Fawkes sets found:"; ls -d "$R"/prot_fawkes_* 2>/dev/null
for s in low min; do
  if [ -d "$R/prot_fawkes_$s/train" ]; then qual "fawkes_$s" "$R/prot_fawkes_$s/train" || exit 1
  else echo "   $R/prot_fawkes_$s/train not found (not generated)"; fi
done
# ---- 2. victims (4 at once), then per-probe predictions checked against the saved accuracy
victim () { local t=$1 a=$2 P=$OUT/prot_$1 V=$OUT/victim_$1_$2
  job "victim_${t}_$a" "$PY" train_fr.py --arch $a --train "$P/train" --val "$P/val" --out "$V" --probe clean_test="$DATA/test" \
      --probe "prot_train=$P/train" --subset "$M" --workers 4 --device cuda:0 && [ -f "$V/results.json" ] || { rm -f "$ST/victim_${t}_$a.done"; return 1; }
  job "pred_${t}_$a" "$PY" -W ignore settle/per_probe.py --model "$V/model.pt" --arch $a --ref "$DATA/train" --probe "$DATA/test" \
      --out "$OUT/preds/thr${t}_$a" --check-json "$V/results.json" --check-key clean_test_acc --device cuda:0 || return 1
  grep -q 'RESULT MATCH' "$LOG/pred_${t}_$a.log" || { echo "!! saved accuracy not reproduced for $t $a"; return 1; }; }
fail=0
for t in $THRS; do for a in convnext_base resnet101; do victim $t $a & done; done
for j in $(jobs -p); do wait $j || fail=1; done
[ $fail -eq 0 ] || { echo "!! some victims failed; rerun launch.sh to resume"; exit 1; }
# ---- 3. report
job report "$PY" "$C/hvsm_thr/report.py" || exit 1
echo "*****  PRINT FOR ME  *****  $(date)"; cat "$OUT/SUMMARY.txt"; echo "*****"
log "hvsm_thr finished"
