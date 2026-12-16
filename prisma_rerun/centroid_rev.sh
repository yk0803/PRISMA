#!/usr/bin/env bash
# R3 reverse attack, centroid variant. Attacker model = victim_corrected_convnext_base (as in vit_rev.sh).
# Targets = each class's own protected-image centroid in that model. Probes protected toward their own
# class centroid with protect.py --mode corrected, then all six victims re-scored. Resumable; safe to kill.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
DATA=$HOME/PRISMA/PRISMA_data; RUNS=$HOME/PRISMA/runs; MINORS=$HOME/PRISMA/minors.txt; LOG=$RUNS/logs; GPU=${GPU:-0}
P=$RUNS/prot_corrected; ATK=$RUNS/attacker_centroid; AM=$RUNS/victim_corrected_convnext_base/model.pt
mkdir -p "$ATK" "$LOG"
ts () { date +%T; }

if [ ! -f "$ATK/targets.pth" ]; then
  echo "[$(ts)] 1/3 centroid targets in attacker model"
  python -W ignore centroid_targets.py --model "$AM" --train "$P/train" --out "$ATK/targets.pth" --device cuda:$GPU \
    > "$LOG/centroid_targets.log" 2>&1 || { echo "!! centroid targets failed (see $LOG/centroid_targets.log)"; exit 1; }
  tail -n 1 "$LOG/centroid_targets.log"
else echo "[skip] targets"; fi

if [ ! -f "$ATK/test/.done" ]; then
  echo "[$(ts)] 2/3 protecting 1305 probes toward own-class centroids"
  stdbuf -oL -eL python -W ignore protect.py --model "$AM" --targets "$ATK/targets.pth" --src "$DATA/test" --dst "$ATK/test" \
      --mode corrected --device cuda:$GPU 2>&1 | stdbuf -oL tee "$LOG/centroid_protect.log" | stdbuf -oL grep --line-buffered -vE '^\s*$|[Ww]arn'
  [ "${PIPESTATUS[0]}" -eq 0 ] && touch "$ATK/test/.done" || { echo "!! probe protection failed (see $LOG/centroid_protect.log)"; exit 1; }
else echo "[skip] probes"; fi

echo "[$(ts)] 3/3 re-scoring victims"
for a in convnext_base resnet101 vgg16 efficientnet_b0 mobilenet_v3_large dinov2_vitb14; do
  v=$RUNS/victim_corrected_$a; o=$ATK/eval_$a.json
  if [ -f "$o" ]; then echo "[skip] $a"; continue; fi
  [ -f "$v/model.pt" ] || { echo "!! missing $v/model.pt"; continue; }
  python -W ignore eval.py --model "$v/model.pt" --ref "$P/train" --arch $a --probe reverse="$ATK/test" \
      --subset "$MINORS" --out "$o" --device cuda:$GPU > "$LOG/centroid_eval_$a.log" 2>&1 \
    && echo "  [$(ts)] $a done" || { echo "!! eval $a failed (see $LOG/centroid_eval_$a.log)"; exit 1; }
done

python - "$RUNS" <<'PY' | tee "$ATK/SUMMARY.txt"
import json, os, sys
R = sys.argv[1]; n = 1305
def acc(f):
    try: return float(json.load(open(f))['reverse_acc'])
    except Exception: return None
def base(a):
    try: return float(json.load(open(f'{R}/victim_corrected_{a}/results.json'))['clean_test_acc'])
    except Exception: return None
try:
    from scipy.stats import fisher_exact
except Exception:
    fisher_exact = None
print('*****  PRINT FOR ME  *****')
print(f'{"victim":20}{"PRISMA":>8}{"stage1":>8}{"centroid":>10}{"worst":>8}{"p(cent>PRISMA)":>16}')
for a in ['convnext_base', 'resnet101', 'vgg16', 'efficientnet_b0', 'mobilenet_v3_large', 'dinov2_vitb14']:
    b, s1 = base(a), acc(f'{R}/attacker/eval_{a}.json')
    c, w = acc(f'{R}/attacker_centroid/eval_{a}.json'), acc(f'{R}/reverse_corrected_{a}/eval.json')
    p = ''
    if fisher_exact and b is not None and c is not None:
        k0, k1 = round(b * n / 100), round(c * n / 100)
        p = f'{fisher_exact([[k1, n - k1], [k0, n - k0]], alternative="greater")[1]:.1e}'
    f = lambda v: '-' if v is None else f'{v:.1f}'
    print(f'{a:20}{f(b):>8}{f(s1):>8}{f(c):>10}{f(w):>8}{p:>16}')
for a in ['convnext_base', 'resnet101', 'vgg16', 'efficientnet_b0', 'mobilenet_v3_large', 'dinov2_vitb14']:
    try:
        d = json.load(open(f'{R}/attacker_centroid/eval_{a}.json'))
        print(f'minors {a}: {d.get("reverse_acc_subset", "-"):.1f}')
    except Exception: pass
print('*****')
PY
echo "[$(ts)] finished; summary saved to $ATK/SUMMARY.txt"
