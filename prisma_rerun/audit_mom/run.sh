#!/usr/bin/env bash
set -uo pipefail
export PYTHONUNBUFFERED=1
PY=/home/younas/miniconda3/bin/python
C=/home/younas/PRISMA/prisma_rerun
R=/home/younas/PRISMA/runs
SUB=$R/audit/M/subset
OUT=$R/audit_mom; ST=$OUT/state; LOG=$OUT/logs; mkdir -p "$ST" "$LOG" "$OUT/prot" "$OUT/metrics" "$OUT/proxy" "$OUT/gate"
GPU=${GPU:-1}; PAR=${PAR:-3}
PS=${PS:-$C/protect_mom.py}
SUR=$R/surrogate/model.pt; TG=$R/targets_ntic2.pth
PA="--mode corrected --stop psnrhvsm --hvsm-thr 37.5"
A2=0.00784313725; A32=0.12549019608; A64=0.25098039216; A128=0.50196078431
log () { echo ">> $(date '+%F %T') $*"; }
job () { local n=$1; shift
  [ -f "$ST/$n.done" ] && { echo "[skip] $n"; return 0; }
  log "START $n"
  ( cd "$C" && CUDA_VISIBLE_DEVICES=$GPU "$@" ) > "$LOG/$n.log" 2>&1; local rc=$?
  if [ $rc -eq 0 ]; then touch "$ST/$n.done"; log "DONE  $n"; else log "FAILED $n (exit $rc)"; tail -n 20 "$LOG/$n.log"; fi
  return $rc; }
for f in "$SUR" "$TG" "$SUB/subset.txt" "$C/protect.py" "$C/metrics.py" "$C/audit/proxy.py" "$C/audit/protect_mifgsm.py"; do
  [ -e "$f" ] || { echo "!! missing $f"; exit 1; }; done
echo "subset: $(wc -l < "$SUB/subset.txt") images"
# ---- 0. build protect_mom.py and check it reproduces protect.py (flags off) and protect_mifgsm.py (--sign-step)
job G_build "$PY" "$C/audit_mom/mkprotect.py" "$C/protect.py" "$C/protect_mom.py" || exit 1
job G_ref_l2   "$PY" protect.py                --model "$SUR" --targets "$TG" --src "$SUB/src" --dst "$OUT/gate/ref_l2" $PA --limit 16 --device cuda:0 || exit 1
job G_new_l2   "$PY" "$PS"                     --model "$SUR" --targets "$TG" --src "$SUB/src" --dst "$OUT/gate/new_l2" $PA --limit 16 --device cuda:0 || exit 1
job G_ref_sign "$PY" audit/protect_mifgsm.py   --model "$SUR" --targets "$TG" --src "$SUB/src" --dst "$OUT/gate/ref_sign" $PA --limit 16 --decay 1 --alpha 0.000392157 --device cuda:0 || exit 1
job G_new_sign "$PY" "$PS" --sign-step         --model "$SUR" --targets "$TG" --src "$SUB/src" --dst "$OUT/gate/new_sign" $PA --limit 16 --decay 1 --alpha 0.000392157 --device cuda:0 || exit 1
job G_cmp_l2   "$PY" "$C/audit_mom/cmp.py" "$OUT/gate/ref_l2" "$OUT/gate/new_l2" 1 || { echo "!! protect_mom.py does not reproduce protect.py; stopping"; exit 1; }
job G_cmp_sign "$PY" "$C/audit_mom/cmp.py" "$OUT/gate/ref_sign" "$OUT/gate/new_sign" 1 || { echo "!! --sign-step does not reproduce protect_mifgsm.py; stopping"; exit 1; }
cat "$LOG/G_cmp_l2.log" "$LOG/G_cmp_sign.log"
# ---- reference sets: current PRISMA and PRISMA without smoothing, restricted to the 256 subset
mkref () { local name=$1 src=$2 dst=$OUT/prot/$1
  "$PY" - "$SUB/subset.txt" "$src" "$dst" <<'PYEOF'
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
}
evalset () { local n=$1
  job "M_$n" "$PY" -W ignore metrics.py --clean "$SUB/src" --prot "$OUT/prot/$n" --out "$OUT/metrics/$n.json" --device cuda:0 || return 1
  job "X_$n" "$PY" -W ignore audit/proxy.py --code "$C" --data /home/younas/PRISMA/PRISMA_data --subset "$SUB/subset.txt" --runs "$R" \
      --out "$OUT/proxy" --device cuda:0 "$n=$OUT/prot/$n" || return 1; }
run () { local n=$1; shift   # <name> <protect args...>
  job "P_$n" "$PY" -W ignore "$PS" --model "$SUR" --targets "$TG" --src "$SUB/src" --dst "$OUT/prot/$n" "$@" --device cuda:0 && evalset "$n"; }
waitpar () { while [ "$(jobs -rp | wc -l)" -ge "$PAR" ]; do wait -n; done; }
[ -f "$ST/refs.done" ] || { mkref ref_prisma "$R/prot_hvsm/train" && mkref ref_nosmooth "$R/prot_hvsm_nosmooth/train" && touch "$ST/refs.done"; } || exit 1
evalset ref_prisma & waitpar
evalset ref_nosmooth & waitpar
# ---- A: momentum with a fixed step length (alpha * mom / ||mom||_2)
for mu in 0 0.5 0.9 1.0; do for al in 32 64 128; do
  eval "AL=\$A$al"; run "A_m${mu}_a$al" $PA --mom-norm --decay $mu --alpha $AL & waitpar
done; done
# ---- C: literature conditions (eps 16/255, 10 iterations, sign step alpha 1.6/255, no PSNR stop, no input blur)
CL="--mode corrected --stop psnr_y --psnr-thr -1000 --max-steps 10 --eps 0.06274509804 --alpha 0.00627450980 --sign-step --no-smoothing"
run C_m0      $CL --decay 0 & waitpar
run C_m1      $CL --decay 1 & waitpar
run C_m0_ti7  $CL --decay 0 --ti-grad 7 & waitpar
run C_m1_ti7  $CL --decay 1 --ti-grad 7 & waitpar
wait
# ---- B: TI-style smoothing on the gradient instead of the input blur, with the current update and with the best A setting
"$PY" "$C/audit_mom/report.py" --best-a > "$ST/bestA.txt" || { echo "!! could not pick the best A setting"; exit 1; }
read BEST BARGS < "$ST/bestA.txt"; echo "best A setting: $BEST ($BARGS)"
for k in 5 7; do
  run "B_cur_ti$k" $PA --decay 1 --alpha $A2 --no-smoothing --ti-grad $k & waitpar
  run "B_best_ti$k" $PA $BARGS --no-smoothing --ti-grad $k & waitpar
done
wait
# ---- report
"$PY" "$C/audit_mom/report.py" > "$LOG/report.log" 2>&1 || { tail -n 20 "$LOG/report.log"; exit 1; }
echo "*****  PRINT FOR ME  *****  $(date)"; cat "$OUT/SUMMARY.txt"; echo "*****"
grep -l FAILED "$LOG"/*.log 2>/dev/null && echo "!! some jobs failed (see above)"
log "audit_mom finished"
