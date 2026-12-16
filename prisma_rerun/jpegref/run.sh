#!/usr/bin/env bash
set -uo pipefail
PY=/home/younas/miniconda3/bin/python
C=/home/younas/PRISMA/prisma_rerun
DATA=/home/younas/PRISMA/PRISMA_data
PRIS=/home/younas/PRISMA/runs/prot_hvsm
OUT=/home/younas/PRISMA/runs/final/jpeg_ref
ST=$OUT/state; LOG=$OUT/logs; mkdir -p "$ST" "$LOG" "$OUT/sets" "$OUT/victims"
GPU=${GPU:-1}
log () { echo ">> $(date '+%F %T') $*"; }

# ---- preflight
for f in --arch --train --val --out --probe; do
  grep -q -- "'$f'" "$C/train_fr.py" || { echo "!! train_fr.py has no $f argument; stopping"; exit 1; }
done
for s in "$DATA/train" "$DATA/val" "$DATA/test" "$PRIS/train" "$PRIS/val"; do
  [ -d "$s" ] || { echo "!! missing $s; stopping"; exit 1; }
  echo "   $s: $(find -L "$s" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l) images"
done

# ---- 1. JPEG sets
for src in clean prisma; do
  for q in 75 10; do
    for sp in train val; do
      name=${src}_q${q}_${sp}; [ -f "$ST/$name.done" ] && { echo "[skip] $name"; continue; }
      [ $src = clean ] && S=$DATA/$sp || S=$PRIS/$sp
      log "START $name"
      if "$PY" -u "$C/jpegref/jpeg_set.py" "$S" "$OUT/sets/${src}_q${q}/$sp" $q > "$LOG/$name.log" 2>&1; then
        touch "$ST/$name.done"; tail -n 1 "$LOG/$name.log"
      else log "FAILED $name"; tail -n 20 "$LOG/$name.log"; exit 1; fi
    done
  done
done

# ---- 2. four ConvNeXt victims, concurrently on one GPU
train () {
  local tag=$1 V=$OUT/victims/$1
  [ -f "$ST/train_$tag.done" ] && { echo "[skip] train_$tag"; return 0; }
  rm -rf "$V"
  log "START train_$tag (cuda:$GPU)"
  ( cd "$C" && CUDA_VISIBLE_DEVICES=$GPU "$PY" -u train_fr.py --arch convnext_base --train "$OUT/sets/$tag/train" --val "$OUT/sets/$tag/val" \
      --out "$V" --probe clean_test=$DATA/test --workers 4 ) > "$LOG/train_$tag.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ] && [ -f "$V/model.pt" ]; then touch "$ST/train_$tag.done"; log "DONE  train_$tag"
  else log "FAILED train_$tag (exit $rc)"; tail -n 25 "$LOG/train_$tag.log"; return 1; fi
}
fail=0
for t in clean_q75 clean_q10 prisma_q75 prisma_q10; do train $t & done
for j in $(jobs -p); do wait $j || fail=1; done

# ---- 3. results
echo "*****  PRINT FOR ME  *****  $(date)"
echo "Reference (saved runs): unprotected ConvNeXt 77.93; PRISMA 13.03; earlier JPEG check PRISMA q75 14.6, q10 19.3"
for t in clean_q75 clean_q10 prisma_q75 prisma_q10; do
  V=$OUT/victims/$t; echo "== $t"
  grep -ih 'clean_test' "$LOG/train_$t.log" | tail -n 3
  for j in "$V"/*.json; do [ -f "$j" ] && [ $(stat -c %s "$j") -lt 20000 ] && { echo "   $j"; cat "$j"; echo; }; done
done
echo "*****"
[ $fail -eq 0 ] && log "jpeg_ref finished" || { log "jpeg_ref finished WITH FAILURES"; exit 1; }
