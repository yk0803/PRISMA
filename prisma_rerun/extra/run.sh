#!/usr/bin/env bash
set -uo pipefail
PY=/home/younas/miniconda3/bin/python
C=/home/younas/PRISMA/prisma_rerun
R=/home/younas/PRISMA/runs
LF=$R/final/lowkey_final
DATA=/home/younas/PRISMA/PRISMA_data
M=/home/younas/PRISMA/minors.txt
OUT=$LF/extra; ST=$OUT/state; LOG=$OUT/logs; mkdir -p "$ST" "$LOG" "$OUT/preds" "$OUT/facenet"
GPU=${GPU:-1}
log () { echo ">> $(date '+%F %T') $*"; }
step () {
  local name=$1; shift
  [ -f "$ST/$name.done" ] && { echo "[skip] $name"; return 0; }
  log "START $name"
  if "$@" > "$LOG/$name.log" 2>&1; then touch "$ST/$name.done"; log "DONE  $name"; tail -n 3 "$LOG/$name.log"
  else local rc=$?; log "FAILED $name (exit $rc)"; tail -n 30 "$LOG/$name.log"; return $rc; fi
}
# ---- 1. per-probe predictions of the 5 new LowKey minors-only victims (checked against their saved accuracy)
pp () {
  local a=$1 V=$LF/runs/victim_lowkey_minors_$1
  ( cd "$C" && CUDA_VISIBLE_DEVICES=$GPU "$PY" -u settle/per_probe.py --model "$V/model.pt" --arch $a --ref "$DATA/train" \
      --probe "$DATA/test" --out "$OUT/preds/min_lowkey_$a" --check-json "$V/results.json" --check-key clean_test_acc_subset \
      --subset "$M" --device cuda:0 ) || return 1
  grep -q 'RESULT MATCH' "$LOG/pp_$a.log" || { echo "!! saved accuracy not reproduced for $a"; return 1; }
}
for a in convnext_base resnet101 vgg16 efficientnet_b0 mobilenet_v3_large; do step pp_$a pp $a || exit 1; done
# ---- 2. frozen FaceNet with per-probe output (copy of facenet_eval.py that also saves pred/label/minors mask)
mkpp () {
  "$PY" - <<'PYEOF'
import sys
src = '/home/younas/PRISMA/prisma_rerun/facenet_eval.py'; dst = '/home/younas/PRISMA/prisma_rerun/facenet_eval_pp.py'
s = open(src).read()
old = "    json.dump(res, open(a.out, 'w'), indent=1)\n"
new = old + ("    import numpy as _np\n    _k = locals().get('keep')\n"
             "    _np.savez(a.out[:-5] + '.npz', pred=pred.cpu().numpy(), lab=p_lab.cpu().numpy(),\n"
             "              keep=(_np.asarray(_k.cpu() if hasattr(_k, 'cpu') else _k) if _k is not None else _np.zeros(0)))\n")
if s.count(old) != 1: sys.exit(f'!! anchor found {s.count(old)} times in facenet_eval.py')
open(dst, 'w').write(s.replace(old, new)); print('written', dst)
PYEOF
  "$PY" -m py_compile "$C/facenet_eval_pp.py"
}
step mk_facenet_pp mkpp || exit 1
fn () {
  ( cd "$C" && CUDA_VISIBLE_DEVICES=$GPU "$PY" -u facenet_eval_pp.py --gallery "$2" --probe "$DATA/test" --subset "$M" \
      --out "$OUT/facenet/$1.json" --device cuda:0 ) && cat "$OUT/facenet/$1.json"
}
step fn_clean  fn clean  "$DATA/train"                  || exit 1
step fn_prisma fn prisma "$R/prot_hvsm/train"           || exit 1
step fn_fawkes fn fawkes "$R/prot_fawkes_mid/train"     || exit 1
step fn_lowkey fn lowkey "$LF/runs/prot_lowkey/train"   || exit 1
# ---- 3. IR-50 per-probe from the saved embeddings
step ir50 "$PY" -u "$C/extra/ir50_pp.py" --out "$OUT/ir50_pp.npz" || exit 1
# ---- 4. report
step report "$PY" -u "$C/extra/report.py" || exit 1
echo "*****  PRINT FOR ME  *****  $(date)"; cat "$LF/SUMMARY_extra.txt"; echo "*****"
log "extra finished"
