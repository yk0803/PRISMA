#!/usr/bin/env bash
# Fawkes (official, MODE) on the PRISMA protocol: protect val+train, 5 victims, metrics, CI/Fisher vs PRISMA. Resumable.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
MODE=${MODE:-mid}
DATA=$HOME/PRISMA/PRISMA_data; RUNS=$HOME/PRISMA/runs; MINORS=$HOME/PRISMA/minors.txt
PF=$RUNS/prot_fawkes_$MODE; WK=$HOME/PRISMA/fawkes_work_$MODE; LOG=$RUNS/logs; mkdir -p "$LOG" "$WK"
GPU=${GPU:-0}; W=${WORKERS:-10}; NP=$(nproc); TH=$(( NP / W )); [ $TH -lt 1 ] && TH=1; SHARD=40
FAWKES_BIN=${FAWKES_BIN:-$(conda info --base 2>/dev/null)/envs/fawkes/bin/fawkes}
[ -x "$FAWKES_BIN" ] || { echo "!! no fawkes at $FAWKES_BIN"; exit 1; }
ts () { date +%H:%M:%S; }
run_shard () { local sd=$1; [ -f "$sd/.done" ] && return 0
  for l in "$sd"/*; do case "$l" in *_cloaked.png) continue;; esac
    s=${l%.*}; ls "$s"_cloaked.png "$s"_${MODE}_cloaked.png >/dev/null 2>&1 && rm -f "$l"; done
  ls "$sd" | grep -qv '_cloaked\.png$' || { touch "$sd/.done"; return 0; }
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=$TH TF_NUM_INTRAOP_THREADS=$TH TF_NUM_INTEROP_THREADS=2 TF_CPP_MIN_LOG_LEVEL=3 \
  "$FAWKES_BIN" -d "$sd" -m "$MODE" --batch-size 16 >"$sd/.log" 2>&1 && touch "$sd/.done" \
    || echo "!! $(basename "$sd") failed (see $sd/.log); rerun to resume"; }
export -f run_shard; export TH FAWKES_BIN MODE
echo "[$(ts)] Fawkes $MODE | $W processes x $TH threads (CPU) | victims on cuda:$GPU"
for S in val train; do
  [ -f "$PF/$S/.assembled" ] && { echo "[skip] $S protected"; continue; }
  N=$(find "$DATA/$S" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l)
  python - "$DATA/$S" "$WK/$S" $SHARD <<'PY'
import os, sys
src, wk, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
it = [(c, f) for c in sorted(os.listdir(src)) if os.path.isdir(os.path.join(src, c))
      for f in sorted(os.listdir(os.path.join(src, c))) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
for i in range(0, len(it), k):
    sd = os.path.join(wk, f'shard_{i // k:04d}'); os.makedirs(sd, exist_ok=True)
    if os.path.exists(os.path.join(sd, '.done')): continue
    for c, f in it[i:i + k]:
        l = os.path.join(sd, f'{c}__{f}'); stem = os.path.splitext(l)[0]
        if not os.path.lexists(l) and not any(os.path.exists(stem + x) for x in ('_cloaked.png', f'_{os.environ["MODE"]}_cloaked.png')):
            os.symlink(os.path.join(src, c, f), l)
PY
  echo "[$(ts)] protecting $S ($N images, $(ls -d "$WK/$S"/shard_* | wc -l) shards)"
  ls -d "$WK/$S"/shard_* | xargs -P "$W" -I{} bash -c 'run_shard {}' &
  XP=$!; T0=$(date +%s); D0=$(find "$WK/$S" -name '*_cloaked.png' | wc -l)
  while kill -0 $XP 2>/dev/null; do sleep 60
    D=$(find "$WK/$S" -name '*_cloaked.png' | wc -l); R=$(( D - D0 )); EL=$(( $(date +%s) - T0 ))
    [ $R -gt 0 ] && ETA="$(( EL * (N - D) / R / 60 )) min" || ETA='?'
    echo "[$(ts)] fawkes $MODE $S  $D/$N ($(( 100 * D / N ))%)  shards done $(find "$WK/$S" -name .done | wc -l)  eta ~$ETA"; done
  wait $XP
  [ "$(find "$WK/$S" -name .done | wc -l)" -eq "$(ls -d "$WK/$S"/shard_* | wc -l)" ] || { echo "!! unfinished shards; rerun to resume"; exit 1; }
  python - "$DATA/$S" "$WK/$S" "$PF/$S" <<'PY'
import os, re, sys
from PIL import Image
src, wk, dst = sys.argv[1:4]; idx = {}
for sd in os.listdir(wk):
    p = os.path.join(wk, sd)
    if sd.startswith('shard_'):
        for f in os.listdir(p):
            m = re.match(r'(.+?)(_(?:low|mid|high))?_cloaked\.png$', f)
            if m: idx[m.group(1)] = os.path.join(p, f)
ok, nf = 0, []
for c in sorted(os.listdir(src)):
    if not os.path.isdir(os.path.join(src, c)): continue
    os.makedirs(os.path.join(dst, c), exist_ok=True)
    for f in sorted(os.listdir(os.path.join(src, c))):
        if not f.lower().endswith(('.jpg', '.jpeg', '.png')): continue
        st = os.path.splitext(f)[0]; out = os.path.join(dst, c, st + '.png'); h = idx.get(f'{c}__{st}')
        if h: os.replace(h, out); ok += 1
        elif os.path.exists(out): ok += 1
        else: Image.open(os.path.join(src, c, f)).convert('RGB').save(out); nf.append(f'{c}/{f}')
open(os.path.join(dst, '_fawkes_no_face.txt'), 'w').write('\n'.join(nf))
open(os.path.join(dst, '.assembled'), 'w').close()
print(f'assembled {dst}: {ok} cloaked, {len(nf)} no-face left clean')
PY
done
for a in convnext_base resnet101 vgg16 efficientnet_b0 mobilenet_v3_large; do
  o=$RUNS/victim_fawkes_${MODE}_$a
  [ -f "$o/.done" ] && { echo "[skip] victim $a"; continue; }
  echo "[$(ts)] START victim_fawkes_${MODE}_$a (cuda:$GPU)"
  stdbuf -oL -eL python -W ignore train_fr.py --arch $a --train "$PF/train" --val "$PF/val" --out "$o" \
      --probe clean_test="$DATA/test" --probe prot_train="$PF/train" --subset "$MINORS" --device cuda:$GPU 2>&1 \
    | stdbuf -oL tee "$LOG/victim_fawkes_${MODE}_$a.log" | stdbuf -oL grep --line-buffered -E 'epoch|Error|Traceback' | stdbuf -oL sed "s/^/[$a] /"
  [ "${PIPESTATUS[0]}" -eq 0 ] && touch "$o/.done" || { echo "!! victim $a failed (see $LOG/victim_fawkes_${MODE}_$a.log)"; exit 1; }
done
[ -f "$PF/metrics_train.json" ] || { echo "[$(ts)] metrics on train"; python metrics.py --clean "$DATA/train" --prot "$PF/train" \
    --out "$PF/metrics_train.json" --device cuda:$GPU > "$LOG/metrics_fawkes_$MODE.log" 2>&1 || { echo "!! metrics failed"; exit 1; }; }
python - "$RUNS" "$MODE" <<'PY'
import json, sys
from math import sqrt
from scipy.stats import fisher_exact
R, M = sys.argv[1:3]; z = 1.959964
def wil(k, n):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)
print(f'=== Fawkes {M} vs PRISMA, clean probes ===')
print(f'{"victim":<20}{"PRISMA":>8}{"Fawkes":>8}  {"95% Wilson":<14}{"Fisher p":>10}{"held-out":>10}{"prot-train":>11}{"minors":>8}')
for a in ['convnext_base', 'resnet101', 'vgg16', 'efficientnet_b0', 'mobilenet_v3_large']:
    f = json.load(open(f'{R}/victim_fawkes_{M}_{a}/results.json')); p = json.load(open(f'{R}/victim_corrected_{a}/results.json'))
    n = f['clean_test_n']; kf = round(f['clean_test_acc'] * n / 100); kp = round(p['clean_test_acc'] * n / 100)
    lo, hi = wil(kf, n); pv = fisher_exact([[kp, n - kp], [kf, n - kf]], alternative='less')[1]
    print(f'{a:<20}{p["clean_test_acc"]:>8.1f}{f["clean_test_acc"]:>8.1f}  [{lo:.1f}, {hi:.1f}]  {pv:>10.1e}{f["val_acc"]:>10.1f}'
          f'{f["prot_train_acc"]:>11.2f}{f["clean_test_acc_subset"]:>8.1f}')
s = json.load(open(f'{R}/prot_fawkes_{M}/metrics_train.json'))['summary']
print('quality (3973 train):', ' '.join(f'{k}={v["mean"]:.4g}' for k, v in s.items() if isinstance(v, dict)))
for S in ['val', 'train']:
    print(S, 'no-face:', sum(1 for l in open(f'{R}/prot_fawkes_{M}/{S}/_fawkes_no_face.txt') if l.strip()))
PY
