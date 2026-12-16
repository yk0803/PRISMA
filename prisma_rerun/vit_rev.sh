#!/usr/bin/env bash
# (A) DINOv2 ViT-B/14 victim, clean vs PRISMA-protected, same split/probes (R4.7).
# (B) Realistic reverse attack: attacker = ConvNeXt trained on the scraped PRISMA images (victim_corrected_convnext_base);
#     attacker runs Stage 1 on it for their own targets, reverse-protects the probes, all victims re-scored (R3/R2.3).
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
DATA=$HOME/PRISMA/PRISMA_data; RUNS=$HOME/PRISMA/runs; MINORS=$HOME/PRISMA/minors.txt; LOG=$RUNS/logs; GPU=${GPU:-0}
P=$RUNS/prot_corrected; ATK=$RUNS/attacker; mkdir -p "$ATK" "$LOG"
VIT="--arch dinov2_vitb14 --lr 1e-5 --weight-decay 0.05 --label-smoothing 0.1 --warmup 2 --cosine --epochs 30 --min-epochs 10 --patience 5"
for tag in clean corrected; do
  o=$RUNS/victim_${tag}_dinov2_vitb14; [ -f "$o/.done" ] && { echo "[skip] $o"; continue; }
  [ $tag = clean ] && TR=$DATA/train VA=$DATA/val || TR=$P/train VA=$P/val
  echo "[$(date +%T)] DINOv2 victim ($tag)"
  stdbuf -oL -eL python -W ignore train_fr.py $VIT --train "$TR" --val "$VA" --out "$o" --probe clean_test="$DATA/test" \
      --probe prot_train="$TR" --subset "$MINORS" --device cuda:$GPU 2>&1 | stdbuf -oL tee "$LOG/victim_${tag}_dinov2.log" \
    | stdbuf -oL grep --line-buffered -E 'epoch|Error|Traceback' | stdbuf -oL sed "s/^/[dinov2 $tag] /"
  [ "${PIPESTATUS[0]}" -eq 0 ] && touch "$o/.done" || { echo "!! dinov2 $tag failed (see $LOG/victim_${tag}_dinov2.log)"; exit 1; }
done
AM=$RUNS/victim_corrected_convnext_base/model.pt
[ -f "$ATK/targets.pth" ] || { echo "[$(date +%T)] attacker Stage 1 (own targets from own ConvNeXt)"
  python -W ignore targets.py --model "$AM" --train "$P/train" --ntic 1 --out "$ATK/targets.pth" --device cuda:$GPU > "$LOG/attacker_targets.log" 2>&1 \
    || { echo "!! attacker targets failed (see $LOG/attacker_targets.log)"; exit 1; }; }
if [ ! -f "$ATK/test/.done" ]; then echo "[$(date +%T)] attacker reverse-protects the 1305 probes"
  stdbuf -oL -eL python -W ignore protect.py --model "$AM" --targets "$ATK/targets.pth" --src "$DATA/test" --dst "$ATK/test" \
      --mode corrected --device cuda:$GPU 2>&1 | stdbuf -oL tee "$LOG/attacker_protect.log" | stdbuf -oL tail -n +1 | stdbuf -oL grep --line-buffered -vE '^\s*$'
  [ "${PIPESTATUS[0]}" -eq 0 ] && touch "$ATK/test/.done" || { echo "!! attacker protect failed"; exit 1; }
fi
for a in convnext_base resnet101 vgg16 efficientnet_b0 mobilenet_v3_large dinov2_vitb14; do
  v=$RUNS/victim_corrected_$a; o=$ATK/eval_$a.json
  [ -f "$o" ] || [ ! -f "$v/model.pt" ] || python -W ignore eval.py --model "$v/model.pt" --ref "$P/train" --arch $a \
      --probe reverse=$ATK/test --subset "$MINORS" --out "$o" --device cuda:$GPU > "$LOG/attacker_eval_$a.log" 2>&1 \
    || { echo "!! eval $a failed (see $LOG/attacker_eval_$a.log)"; exit 1; }
done
python - "$RUNS" <<'PY'
import json, os, sys
R = sys.argv[1]; num = lambda d: {k: round(v, 2) for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
print('=== DINOv2 ViT-B/14 victim ===')
for t in ['clean', 'corrected']:
    r = json.load(open(f'{R}/victim_{t}_dinov2_vitb14/results.json'))
    print(t, {k: round(r[k], 2) for k in ['epochs_run', 'val_acc', 'clean_test_acc', 'clean_test_acc_subset', 'prot_train_acc'] if k in r})
print('=== reverse attack: attacker-own model+targets  vs  worst case (our surrogate+targets) ===')
for a in ['convnext_base', 'resnet101', 'vgg16', 'efficientnet_b0', 'mobilenet_v3_large', 'dinov2_vitb14']:
    f, w = f'{R}/attacker/eval_{a}.json', f'{R}/reverse_corrected_{a}/eval.json'
    print(a, 'attacker:', num(json.load(open(f))) if os.path.exists(f) else '-', '| worst:', num(json.load(open(w))) if os.path.exists(w) else '-')
PY
