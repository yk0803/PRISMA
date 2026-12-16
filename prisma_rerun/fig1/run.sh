#!/usr/bin/env bash
# 1) accuracies without the probes duplicated in train/val  2) Figure 1 calibration LowKey with align_corners=True
set -uo pipefail
PY=/home/younas/miniconda3/bin/python
C=/home/younas/PRISMA/prisma_rerun
LF=/home/younas/PRISMA/runs/final/lowkey_final
SHH=$LF/home
OUT=/home/younas/PRISMA/runs/final/fig1_dedup
ST=$OUT/state; LOG=$OUT/logs; mkdir -p "$ST" "$LOG"
GPU=${GPU:-1}
log () { echo ">> $(date '+%F %T') $*"; }
step () {
  local name=$1; shift
  if [ -f "$ST/$name.done" ]; then echo "[skip] $name"; return 0; fi
  log "START $name"
  if "$@" > "$LOG/$name.log" 2>&1; then touch "$ST/$name.done"; log "DONE  $name"; tail -n 60 "$LOG/$name.log"
  else local rc=$?; log "FAILED $name (exit $rc)"; tail -n 40 "$LOG/$name.log"; return $rc; fi
}
lkenv () { env HOME="$SHH" LK_AC=1 PYTHONPATH="$C/lowkey_env/site${PYTHONPATH:+:$PYTHONPATH}" PATH="/home/younas/miniconda3/bin:$PATH" GPU="$GPU" "$@"; }

dedup () { "$PY" -u "$C/fig1/dedup.py" --out "$OUT/dedup"; }

calib () {
  for s in lowkey_calib.sh make_noisy_figure.sh; do
    [ -f "$C/$s" ] || { echo "!! missing $C/$s"; return 1; }
    if grep -n '/home/younas/PRISMA' "$C/$s"; then echo "!! $C/$s uses absolute /home/younas/PRISMA paths: it would write outside the shadow home; stopping"; return 1; fi
  done
  touch "$ST/calib.start"
  [ -d "$SHH/PRISMA/runs" ] || { echo "!! shadow runs missing: $SHH/PRISMA/runs"; return 1; }
  mkdir -p "$LF/runs/calib"
  for d in /home/younas/PRISMA/runs/calib/*; do
    b=$(basename "$d"); case "$b" in lowkey*) continue ;; esac
    [ -e "$LF/runs/calib/$b" ] || ln -s "$d" "$LF/runs/calib/$b"
  done
  echo "shadow calib entries:"; ls -l "$LF/runs/calib"
  cd "$C"
  lkenv "$PY" -c "import inspect, torch.nn.functional as F; s=str(inspect.signature(F.affine_grid)); print('affine_grid', s); assert 'align_corners=True' in s, 'fix not active'"
  lkenv env GPUS="$GPU" WORKERS=4 bash "$C/lowkey_calib.sh" 0.005
}

figure () {
  mkdir -p "$OUT/backup_old_fig"
  find /home/younas/PRISMA -xdev -name 'strongest_settings*.pdf' -not -path "$LF/*" -not -path "$OUT/*" -print0 |
    while IFS= read -r -d '' f; do cp -p "$f" "$OUT/backup_old_fig/$(echo "${f#/home/younas/PRISMA/}" | tr '/' '__')"; echo "backed up $f"; done
  touch "$ST/figure.start"
  cd "$C"
  lkenv bash "$C/make_noisy_figure.sh" || return 1
  echo "== PDFs written by this step:"; find /home/younas/PRISMA -xdev -newer "$ST/figure.start" -name '*.pdf' -print
  echo "== new calib result files:"
  find "$LF/runs/calib" -newer "$ST/calib.start" -type f \( -name '*.json' -o -name '*.txt' -o -name '*.csv' \) -size -20k -print -exec cat {} \; 2>&1 | head -n 120
}

log "fig1/dedup start | GPU=$GPU | out $OUT"
step dedup dedup || exit 1
step calib calib || exit 1
step figure figure || exit 1
echo "*****  PRINT FOR ME  *****  $(date)"
cat "$LOG/dedup.log" | sed -n '/^probes /,$p'
sed -n '/== PDFs written/,$p' "$LOG/figure.log"
echo "*****"
log "fig1/dedup finished"
