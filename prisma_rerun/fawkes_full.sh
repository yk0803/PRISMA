#!/usr/bin/env bash
# Fawkes baseline on the SAME protocol as PRISMA: protect all 3973 training images with the official Fawkes
# (low mode, aligned, nothing else changed), then train the 5 CNN victims with the same train_fr.py recipe
# and evaluate on the same 1305 clean probes. Fully resumable: rerun the same command after any kill.
#
#   bash fawkes_full.sh            # everything: check -> protect -> assemble -> victims -> metrics -> summary
#
# Env knobs: WORKERS (parallel Fawkes processes, default nproc/8 capped at 8), GPU (victims, default 1).
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
DATA=${DATA:-$HOME/PRISMA/PRISMA_data}
RUNS=${RUNS:-$HOME/PRISMA/runs}
MINORS=${MINORS:-$HOME/PRISMA/minors.txt}
PF=$RUNS/prot_fawkes
WORK=$HOME/PRISMA/fawkes_work          # shards live here (symlinks in, *_cloaked.png out)
LOG=$RUNS/logs; mkdir -p "$LOG" "$WORK"
GPU=${GPU:-1}
NP=$(nproc); W=$(( NP / 8 )); [ $W -lt 1 ] && W=1; [ $W -gt 8 ] && W=8; WORKERS=${WORKERS:-$W}
THREADS=$(( NP / WORKERS )); [ $THREADS -lt 1 ] && THREADS=1
FAWKES_BIN=${FAWKES_BIN:-$(conda info --base 2>/dev/null)/envs/fawkes/bin/fawkes}
SHARD=40
ts () { date +%H:%M:%S; }

# ---------------------------------------------------------------- 0. checks
[ -x "$FAWKES_BIN" ] || { echo "!! fawkes not found at $FAWKES_BIN"; exit 1; }
NTR=$(find "$DATA/train" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l)
NVAL=$(find "$PF/val" -type f -name '*.png' 2>/dev/null | wc -l)
echo "[$(ts)] train images: $NTR | existing Fawkes val images: $NVAL (expect 385) | workers: $WORKERS x $THREADS threads | victims on cuda:$GPU"
[ "$NVAL" -eq 385 ] || { echo "!! $PF/val does not hold 385 protected images; fix that first"; exit 1; }

# ---------------------------------------------------------------- 1. shard (once)
if [ ! -f "$WORK/.sharded" ]; then
  python - "$DATA/train" "$WORK" $SHARD <<'PY'
import os, sys
src, work, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
items = []
for c in sorted(os.listdir(src)):
    d = os.path.join(src, c)
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                items.append((c, f))
for i in range(0, len(items), k):
    sd = os.path.join(work, f'shard_{i // k:04d}'); os.makedirs(sd, exist_ok=True)
    for c, f in items[i:i + k]:
        link = os.path.join(sd, f'{c}__{f}')
        if not os.path.lexists(link):
            os.symlink(os.path.join(src, c, f), link)
print(f'{len(items)} images in {(len(items) + k - 1) // k} shards')
PY
  touch "$WORK/.sharded"
fi

# ---------------------------------------------------------------- 2. protect (parallel, resumable)
run_shard () { # one shard; drop inputs already cloaked so a resumed shard only does the rest
  local sd=$1
  [ -f "$sd/.done" ] && return 0
  for l in "$sd"/*; do
    case "$l" in *_cloaked.png|*/.done) continue;; esac
    ls "${l%.*}"*_cloaked.png >/dev/null 2>&1 && rm -f "$l"
  done
  if ! ls "$sd" | grep -qv '_cloaked\.png$'; then touch "$sd/.done"; return 0; fi
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$THREADS TF_NUM_INTRAOP_THREADS=$THREADS TF_NUM_INTEROP_THREADS=2 \
  TF_CPP_MIN_LOG_LEVEL=3 "$FAWKES_BIN" -d "$sd" -m low --batch-size 16 >"$sd/.log" 2>&1 \
    && touch "$sd/.done" || echo "!! shard $(basename "$sd") failed (see $sd/.log); rerun to retry"
}
export -f run_shard; export THREADS FAWKES_BIN

if [ ! -f "$WORK/.protected" ]; then
  echo "[$(ts)] Fawkes protecting train ($(ls -d "$WORK"/shard_* | wc -l) shards of $SHARD)..."
  ls -d "$WORK"/shard_* | xargs -P "$WORKERS" -I{} bash -c 'run_shard {}' &
  XP=$!; T0=$(date +%s); D0=$(find "$WORK" -name '*_cloaked.png' | wc -l)
  while kill -0 $XP 2>/dev/null; do
    sleep 60
    D=$(find "$WORK" -name '*_cloaked.png' | wc -l); S=$(find "$WORK" -name .done | wc -l)
    EL=$(( $(date +%s) - T0 )); R=$(( D - D0 ))
    if [ $R -gt 0 ]; then ETA=$(( EL * (NTR - D) / R / 60 )); else ETA='?'; fi
    echo "[$(ts)] fawkes  $D/$NTR images ($(( 100 * D / NTR ))%)  shards done $S  eta ~${ETA} min"
  done
  wait $XP
  NS=$(ls -d "$WORK"/shard_* | wc -l); ND=$(find "$WORK" -name .done | wc -l)
  [ "$ND" -eq "$NS" ] || { echo "!! $((NS-ND)) shards unfinished; rerun the same command to resume"; exit 1; }
  touch "$WORK/.protected"
fi

# ---------------------------------------------------------------- 3. assemble prot_fawkes/train
if [ ! -f "$PF/train/.assembled" ]; then
  python - "$DATA/train" "$WORK" "$PF/train" <<'PY'
import os, re, sys
from PIL import Image
src, work, dst = sys.argv[1:4]
idx = {}   # "<class>__<stem>" -> path of Fawkes output (handles both *_cloaked.png and *_low_cloaked.png)
for sd in os.listdir(work):
    p = os.path.join(work, sd)
    if sd.startswith('shard_') and os.path.isdir(p):
        for f in os.listdir(p):
            if f.endswith('_cloaked.png'):
                idx[re.sub(r'(_low)?_cloaked\.png$', '', f)] = os.path.join(p, f)
cloaked, fallback = 0, []
for c in sorted(os.listdir(src)):
    d = os.path.join(src, c)
    if not os.path.isdir(d):
        continue
    os.makedirs(os.path.join(dst, c), exist_ok=True)
    for f in sorted(os.listdir(d)):
        if not f.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        stem = os.path.splitext(f)[0]
        out = os.path.join(dst, c, stem + '.png')
        hit = idx.get(f'{c}__{stem}')
        if hit:
            os.replace(hit, out); cloaked += 1
        elif os.path.exists(out):   # moved on an earlier, interrupted assemble
            cloaked += 1
        else:  # Fawkes found no face: the image stays unprotected, as it would for a real user
            Image.open(os.path.join(d, f)).convert('RGB').save(out); fallback.append(f'{c}/{f}')
open(os.path.join(dst, '_fawkes_no_face.txt'), 'w').write('\n'.join(fallback))
print(f'assembled: {cloaked} cloaked, {len(fallback)} left clean (no face detected) -> {dst}')
PY
  [ $? -eq 0 ] && touch "$PF/train/.assembled"
fi
echo "[$(ts)] Fawkes train set: $(find "$PF/train" -name '*.png' | wc -l) images; no-face fallbacks: $(grep -c . "$PF/train/_fawkes_no_face.txt" 2>/dev/null || echo 0)"

# ---------------------------------------------------------------- 4. victims (same recipe as PRISMA), GPU $GPU
for a in convnext_base resnet101 vgg16 efficientnet_b0 mobilenet_v3_large; do
  o=$RUNS/victim_fawkes_$a
  [ -f "$o/.done" ] && { echo "[skip] victim_fawkes_$a"; continue; }
  echo "[$(ts)] START victim_fawkes_$a (cuda:$GPU)"
  stdbuf -oL -eL python -W ignore train_fr.py --arch $a --train "$PF/train" --val "$PF/val" --out "$o" \
      --probe clean_test="$DATA/test" --probe prot_train="$PF/train" --subset "$MINORS" --device cuda:$GPU 2>&1 \
    | stdbuf -oL tee "$LOG/victim_fawkes_$a.log" | stdbuf -oL sed "s/^/[fawkes $a] /"
  [ "${PIPESTATUS[0]}" -eq 0 ] && touch "$o/.done" && echo "[$(ts)] DONE victim_fawkes_$a" \
    || { echo "!! victim_fawkes_$a failed (see $LOG/victim_fawkes_$a.log); rerun to resume"; exit 1; }
done

# ---------------------------------------------------------------- 5. quality on the full train set
[ -f "$PF/metrics_train.json" ] || python metrics.py --clean "$DATA/train" --prot "$PF/train" \
    --out "$PF/metrics_train.json" --device cuda:$GPU | tail -40

# ---------------------------------------------------------------- 6. summary to paste back
python - "$RUNS" <<'PY'
import json, os, sys
R = sys.argv[1]; out = {}
for a in ['convnext_base', 'resnet101', 'vgg16', 'efficientnet_b0', 'mobilenet_v3_large']:
    for tag in ['fawkes', 'corrected']:
        f = f'{R}/victim_{tag}_{a}/results.json'
        if os.path.exists(f):
            r = json.load(open(f))
            out[f'{tag}_{a}'] = {k: r.get(k) for k in ['val_acc', 'clean_test_acc', 'clean_test_acc_subset',
                                                     'clean_test_n', 'prot_train_acc', 'prot_train_acc_subset']}
m = f'{R}/prot_fawkes/metrics_train.json'
if os.path.exists(m):
    s = json.load(open(m))['summary']
    out['fawkes_quality_train'] = {k: round(v['mean'], 4) for k, v in s.items() if isinstance(v, dict)}
print('=== PASTE THIS BACK ===')
print(json.dumps(out, indent=1))
PY
