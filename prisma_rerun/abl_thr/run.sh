#!/usr/bin/env bash
set -uo pipefail
export PYTHONUNBUFFERED=1
PY=/home/younas/miniconda3/bin/python
C=/home/younas/PRISMA/prisma_rerun
R=/home/younas/PRISMA/runs
SUB=$R/audit/M/subset
OUT=$R/abl_thr; ST=$OUT/state; LOG=$OUT/logs; mkdir -p "$ST" "$LOG" "$OUT/prot" "$OUT/metrics" "$OUT/proxy"
GPU=${GPU:-1}; PAR=${PAR:-3}
SUR=$R/surrogate/model.pt; TG=$R/targets_ntic2.pth
A32=0.12549019608
log () { echo ">> $(date '+%F %T') $*"; }
job () { local n=$1; shift
  [ -f "$ST/$n.done" ] && { echo "[skip] $n"; return 0; }
  log "START $n"
  ( cd "$C" && CUDA_VISIBLE_DEVICES=$GPU "$@" ) > "$LOG/$n.log" 2>&1; local rc=$?
  if [ $rc -eq 0 ]; then touch "$ST/$n.done"; log "DONE  $n"; else log "FAILED $n (exit $rc)"; tail -n 20 "$LOG/$n.log"; fi
  return $rc; }
waitpar () { while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done; }
for f in "$SUR" "$TG" "$SUB/subset.txt" "$C/protect.py" "$C/metrics.py" "$C/audit/proxy.py"; do [ -e "$f" ] || { echo "!! missing $f"; exit 1; }; done
echo "subset: $(wc -l < "$SUB/subset.txt") images"
evalset () { local n=$1
  job "M_$n" "$PY" -W ignore metrics.py --clean "$SUB/src" --prot "$OUT/prot/$n" --out "$OUT/metrics/$n.json" --device cuda:0 || return 1
  job "X_$n" "$PY" -W ignore audit/proxy.py --code "$C" --data /home/younas/PRISMA/PRISMA_data --subset "$SUB/subset.txt" --runs "$R" \
      --out "$OUT/proxy" --device cuda:0 "$n=$OUT/prot/$n" || return 1; }
# ---- 37.5 dB: existing full sets, restricted to the 256 images (symlinks, nothing copied or changed)
mkref () { local n=$1 src=$2
  [ -f "$ST/ref_$n.done" ] && { echo "[skip] ref_$n"; return 0; }
  "$PY" - "$SUB/subset.txt" "$src" "$OUT/prot/$n" <<'PYEOF' || return 1
import os, sys
sub, src, dst = sys.argv[1:4]; n = 0
for l in open(sub):
    if not l.strip(): continue
    c, f = l.strip().split('/', 1); p = os.path.join(src, c, os.path.splitext(f)[0] + '.png')
    if not os.path.isfile(p): sys.exit(f'!! missing {p}')
    os.makedirs(os.path.join(dst, c), exist_ok=True); q = os.path.join(dst, c, os.path.basename(p))
    if not os.path.lexists(q): os.symlink(p, q)
    n += 1
print(f'{dst}: {n} links')
PYEOF
  echo "$src" > "$OUT/prot/$n.src"; touch "$ST/ref_$n.done"; }
mkref t37.5_full      "$R/prot_hvsm/train"                || exit 1
mkref t37.5_nomom_a32 "$R/prot_hvsm_nomom_fair/train"     || exit 1
mkref t37.5_full_a32  "$R/audit/B1/prot_full_a32/train"   || exit 1
mkref t37.5_nosmooth  "$R/prot_hvsm_nosmooth/train"       || exit 1
mkref t37.5_noaug     "$R/prot_hvsm_noaug/train"          || exit 1
for v in full nomom_a32 full_a32 nosmooth noaug; do evalset "t37.5_$v" & waitpar; done
# ---- 40.0 and 42.0 dB: unmodified protect.py on the 256 images
run () { local n=$1 t=$2; shift 2
  job "P_$n" "$PY" -W ignore protect.py --model "$SUR" --targets "$TG" --src "$SUB/src" --dst "$OUT/prot/$n" \
      --mode corrected --stop psnrhvsm --hvsm-thr "$t" "$@" --device cuda:0 && evalset "$n"; }
for t in 40.0 42.0; do
  run "t${t}_full"      $t                              & waitpar
  run "t${t}_nomom_a32" $t --no-momentum --alpha $A32   & waitpar
  run "t${t}_full_a32"  $t --alpha $A32                 & waitpar
  run "t${t}_nosmooth"  $t --no-smoothing               & waitpar
  run "t${t}_noaug"     $t --no-augment                 & waitpar
done
wait
"$PY" "$C/abl_thr/report.py" > "$LOG/report.log" 2>&1 || { tail -n 20 "$LOG/report.log"; exit 1; }
echo "*****  PRINT FOR ME  *****  $(date)"; cat "$OUT/SUMMARY.txt"; echo "*****"
grep -l 'FAILED\|Traceback' "$LOG"/*.log 2>/dev/null && echo "!! some jobs failed (see above)"
log "abl_thr finished"
