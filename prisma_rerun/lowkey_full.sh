#!/usr/bin/env bash
# LowKey baseline on the SAME protocol as PRISMA and Fawkes: protect val (385) + train (3973) at full
# resolution with the official LowKey code (lowkey_protect.py), train the 5 CNN victims with the same
# train_fr.py recipe, evaluate on the same 1305 clean probes, compute quality metrics.
# Fully resumable: rerun the same command after any kill; finished images/victims are skipped.
#
#   bash lowkey_full.sh
#
# Env knobs: GPU (victims + metrics, default 1), GPUS (GPUs for LowKey workers, default "$GPU"; e.g. "0 1"),
#            WORKERS (total LowKey processes, spread round-robin over GPUS, default 3).
# Changing WORKERS/GPUS between runs is safe: finished images are skipped and the seed is per image.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
DATA=${DATA:-$HOME/PRISMA/PRISMA_data}
RUNS=${RUNS:-$HOME/PRISMA/runs}
MINORS=${MINORS:-$HOME/PRISMA/minors.txt}
LK=${LK:-$HOME/PRISMA/lowkey_src}
SUPP="$LK/supp material"
PL=$RUNS/prot_lowkey
LOG=$RUNS/logs; mkdir -p "$LOG" "$PL"
GPU=${GPU:-1}
WORKERS=${WORKERS:-3}
GPUS=(${GPUS:-$GPU})
ts () { date +%H:%M:%S; }

# ---------------------------------------------------------------- 0. checks
for f in "$SUPP/util/attack_utils.py" "$SUPP/align/detector.py" "$LK/models/evolve_ir50/backbone_ir50_ms1m_epoch120.pth" \
         "$LK/models/buffalo_l/w600k_r50.onnx" "$LK/models/antelopev2/antelopev2/glintr100.onnx"; do
  [ -e "$f" ] || { echo "!! missing $f"; exit 1; }
done
python -c "import cv2" 2>/dev/null || pip install -q opencv-python-headless
python -c "import matplotlib" 2>/dev/null || pip install -q matplotlib
python -c "import onnx, onnx2torch, lpips" 2>/dev/null || pip install -q onnx onnx2torch lpips
echo "[$(ts)] LowKey: official code in '$SUPP' | ensemble IR-50 (MS1M) + R50 (WebFace600K) + R100 (Glint360K) | $WORKERS workers on GPU(s) ${GPUS[*]}"

# ---------------------------------------------------------------- 1. protect val, then train
for s in val train; do
  [ -f "$PL/$s/.done" ] && { echo "[skip] lowkey $s"; continue; }
  NSRC=$(find "$DATA/$s" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l)
  echo "[$(ts)] LowKey protecting $s ($NSRC images, $WORKERS workers)"
  for i in $(seq 0 $((WORKERS-1))); do
    g=${GPUS[$(( i % ${#GPUS[@]} ))]}
    CUDA_VISIBLE_DEVICES=$g stdbuf -oL -eL python -W ignore lowkey_protect.py --src "$DATA/$s" --dst "$PL/$s" \
        --supp "$SUPP" --models "$LK/models" --shard $i --nshards $WORKERS 2>&1 \
      | stdbuf -oL tee -a "$LOG/lowkey_${s}_s$i.log" | stdbuf -oL grep --line-buffered -E "^\[lowkey|Error|Traceback" | stdbuf -oL sed "s/^\[lowkey /[lowkey g$g /" &
  done
  wait
  NOUT=$(find "$PL/$s" -name '*.png' ! -name '*.tmp.png' | wc -l)
  if [ "$NOUT" -eq "$NSRC" ]; then touch "$PL/$s/.done"; echo "[$(ts)] lowkey $s complete: $NOUT images"
  else echo "!! lowkey $s has $NOUT/$NSRC images; rerun the same command to resume (see $LOG/lowkey_${s}_s*.log)"; exit 1; fi
done
NF=$(cat "$PL"/train/_lowkey_no_face_s*.txt 2>/dev/null | grep -c . || true)
echo "[$(ts)] LowKey train set ready; no-face (left unprotected): ${NF:-0}"

# ---------------------------------------------------------------- 2. victims (same recipe as PRISMA/Fawkes)
for a in convnext_base resnet101 vgg16 efficientnet_b0 mobilenet_v3_large; do
  o=$RUNS/victim_lowkey_$a
  [ -f "$o/.done" ] && { echo "[skip] victim_lowkey_$a"; continue; }
  echo "[$(ts)] START victim_lowkey_$a (cuda:$GPU)"
  stdbuf -oL -eL python -W ignore train_fr.py --arch $a --train "$PL/train" --val "$PL/val" --out "$o" \
      --probe clean_test="$DATA/test" --probe prot_train="$PL/train" --subset "$MINORS" --device cuda:$GPU 2>&1 \
    | stdbuf -oL tee "$LOG/victim_lowkey_$a.log" | stdbuf -oL sed "s/^/[lowkey $a] /"
  [ "${PIPESTATUS[0]}" -eq 0 ] && touch "$o/.done" && echo "[$(ts)] DONE victim_lowkey_$a" \
    || { echo "!! victim_lowkey_$a failed (see $LOG/victim_lowkey_$a.log); rerun to resume"; exit 1; }
done

# ---------------------------------------------------------------- 3. quality on the full train set
[ -f "$PL/metrics_train.json" ] || python metrics.py --clean "$DATA/train" --prot "$PL/train" \
    --out "$PL/metrics_train.json" --device cuda:$GPU | tail -40

# ---------------------------------------------------------------- 4. summary to paste back
python - "$RUNS" "${NF:-0}" <<'PY'
import json, os, sys
R, nf = sys.argv[1], sys.argv[2]; out = {'lowkey_no_face_train': int(nf)}
for a in ['convnext_base', 'resnet101', 'vgg16', 'efficientnet_b0', 'mobilenet_v3_large']:
    f = f'{R}/victim_lowkey_{a}/results.json'
    if os.path.exists(f):
        r = json.load(open(f))
        out[f'lowkey_{a}'] = {k: r.get(k) for k in ['val_acc', 'clean_test_acc', 'clean_test_acc_subset',
                                                  'clean_test_n', 'prot_train_acc', 'prot_train_acc_subset']}
m = f'{R}/prot_lowkey/metrics_train.json'
if os.path.exists(m):
    s = json.load(open(m))['summary']
    out['lowkey_quality_train'] = {k: round(v['mean'], 4) for k, v in s.items() if isinstance(v, dict)}
print('=== PASTE THIS BACK ===')
print(json.dumps(out, indent=1))
PY
