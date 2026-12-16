#!/usr/bin/env bash
# FaceNet (VGGFace2) for the baselines, same code as PRISMA: frozen matcher (facenet_eval.py) + trainable victim
# (train_fr.py --arch facenet_ir --img-size 160). Resumable; methods whose protected set is not ready are skipped.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
DATA=$HOME/PRISMA/PRISMA_data; RUNS=$HOME/PRISMA/runs; MINORS=$HOME/PRISMA/minors.txt; LOG=$RUNS/logs; GPU=${GPU:-0}
mkdir -p "$RUNS/facenet" "$LOG"
declare -A PF=([lowkey]=$RUNS/prot_lowkey [fawkes_mid]=$RUNS/prot_fawkes_mid)
for m in lowkey fawkes_mid; do
  P=${PF[$m]}
  if [ ! -f "$P/train/.assembled" ] && [ ! -f "$P/train/.done" ]; then echo "[skip] $m: protected set not ready"; continue; fi
  if [ ! -f "$RUNS/facenet/$m.json" ]; then
    echo "[$(date +%T)] frozen matcher: $m"
    python -W ignore facenet_eval.py --gallery "$P/train" --probe "$DATA/test" --subset "$MINORS" \
      --out "$RUNS/facenet/$m.json" --device cuda:$GPU > "$LOG/facenet_frozen_$m.log" 2>&1 \
      || { echo "!! frozen $m failed (see $LOG/facenet_frozen_$m.log)"; exit 1; }
  fi
  o=$RUNS/victim_${m}_facenet_ir
  if [ ! -f "$o/.done" ]; then
    echo "[$(date +%T)] trainable victim: $m"
    stdbuf -oL -eL python -W ignore train_fr.py --arch facenet_ir --img-size 160 --train "$P/train" --val "$P/val" --out "$o" \
        --probe clean_test="$DATA/test" --probe prot_train="$P/train" --subset "$MINORS" --device cuda:$GPU 2>&1 \
      | stdbuf -oL tee "$LOG/facenet_ir_$m.log" | stdbuf -oL grep --line-buffered -E 'epoch|Error|Traceback' | stdbuf -oL sed "s/^/[$m] /"
    [ "${PIPESTATUS[0]}" -eq 0 ] && touch "$o/.done" || { echo "!! victim $m failed (see $LOG/facenet_ir_$m.log)"; exit 1; }
  fi
done
python - "$RUNS" <<'PY'
import json, os, sys
R = sys.argv[1]
fz = {'clean': 'clean', 'prisma': 'prisma', 'lowkey': 'lowkey', 'fawkes_mid': 'fawkes_mid'}
tr = {'clean': 'victim_clean_facenet_ir', 'prisma': 'victim_corrected_facenet_ir',
      'lowkey': 'victim_lowkey_facenet_ir', 'fawkes_mid': 'victim_fawkes_mid_facenet_ir'}
print(f'{"method":<12}{"frozen":>8}{"frozen minors":>15}{"trained":>9}{"trained minors":>16}{"prot-train":>11}')
for m in fz:
    f = f'{R}/facenet/{fz[m]}.json'; t = f'{R}/{tr[m]}/results.json'
    a = json.load(open(f)) if os.path.exists(f) else {}; b = json.load(open(t)) if os.path.exists(t) else {}
    g = lambda d, k: f'{d[k]:.1f}' if d.get(k) is not None else '-'
    print(f'{m:<12}{g(a,"acc"):>8}{g(a,"acc_subset"):>15}{g(b,"clean_test_acc"):>9}{g(b,"clean_test_acc_subset"):>16}{g(b,"prot_train_acc"):>11}')
PY
