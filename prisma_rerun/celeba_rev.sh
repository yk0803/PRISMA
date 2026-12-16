#!/usr/bin/env bash
# R3 reverse attack with a disjoint-data attacker (pilot on the current PRISMA victims).
#   1. CelebA attacker set (>=30 imgs/identity, MTF look-alikes removed by FaceNet centroid, tau)
#   2. attacker ConvNeXt trained on it (same CNN recipe as our victims)
#   3. per-probe PRISMA targets from the attacker's own model (no knowledge of who the probe is)
#   4. PRISMA Stage 2 on the 1305 clean probes with the attacker's model and targets
#   5. our six PRISMA-trained victims score the reversed probes
# Stop rule for step 4 = the one used for the victims' training images (STOP_ARGS); pilot: luma 40.5 as now.
# Resumable; safe to kill.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
DATA=$HOME/PRISMA/PRISMA_data; RUNS=$HOME/PRISMA/runs; MINORS=$HOME/PRISMA/minors.txt; LOG=$RUNS/logs
GPU=${GPU:-0}; TAU=${TAU:-0.6}; MINIMG=${MINIMG:-30}; NTIC=${NTIC:-2}
VICT=${VICT:-corrected}          # victims: runs/victim_${VICT}_<arch>; their training set: runs/prot_${VICT}
STOP_ARGS=${STOP_ARGS:-""}       # e.g. "--stop psnrhvsm --hvsm-thr 37.5" for the rerun
CD=$RUNS/celeba_attacker_data; AM=$RUNS/attacker_celeba; W=$RUNS/reverse_celeba_$VICT
mkdir -p "$LOG" "$W"
ts () { date +%T; }
grep -q -- "--num-classes" protect.py || { echo "!! run python patch_protect_numclasses.py first"; exit 1; }

if [ ! -f "$CD/build.json" ]; then
  echo "[$(ts)] 1/5 building CelebA attacker set (min $MINIMG imgs, tau $TAU)"
  python -W ignore celeba_attacker_data.py --celeba "$HOME/PoPETs/CelebA" --ours "$DATA/train" --out "$CD" \
      --min-imgs $MINIMG --tau $TAU --device cuda:$GPU 2>&1 | tee "$LOG/celeba_data.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "!! data build failed"; exit 1; }
else echo "[skip] data: $(cat "$CD/build.json" | tr -d '\n ')"; fi

if [ ! -f "$AM/.done" ]; then
  echo "[$(ts)] 2/5 training attacker ConvNeXt on CelebA (cuda:$GPU)"
  stdbuf -oL -eL python -W ignore train_fr.py --arch convnext_base --train "$CD/train" --val "$CD/val" --out "$AM" \
      --workers 6 --device cuda:$GPU 2>&1 | stdbuf -oL tee "$LOG/attacker_celeba.log" \
    | stdbuf -oL grep --line-buffered -E 'epoch|Error|Traceback'
  [ "${PIPESTATUS[0]}" -eq 0 ] && touch "$AM/.done" || { echo "!! attacker training failed (see $LOG/attacker_celeba.log)"; exit 1; }
else echo "[skip] attacker model"; fi

if [ ! -f "$W/targets.pth" ]; then
  echo "[$(ts)] 3/5 per-probe targets from the attacker's model (NTIC=$NTIC)"
  python -W ignore celeba_rev_prep.py --model "$AM/model.pt" --train "$CD/train" --probes "$DATA/test" --out "$W" \
      --ntic $NTIC --device cuda:$GPU 2>&1 | tee "$LOG/celeba_rev_prep.log"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "!! target prep failed"; exit 1; }
else echo "[skip] targets"; fi

K=$(ls -d "$CD/train"/*/ | wc -l)
if [ ! -f "$W/prot/.done" ]; then
  echo "[$(ts)] 4/5 PRISMA Stage 2 on the 1305 probes with the attacker's model ($K classes) $STOP_ARGS"
  stdbuf -oL -eL python -W ignore protect.py --model "$AM/model.pt" --targets "$W/targets.pth" --num-classes $K \
      --src "$W/src" --dst "$W/prot" --mode corrected $STOP_ARGS --device cuda:$GPU 2>&1 \
    | stdbuf -oL tee "$LOG/celeba_rev_protect.log" | stdbuf -oL grep --line-buffered -vE '^\s*$|[Ww]arn'
  [ "${PIPESTATUS[0]}" -eq 0 ] && touch "$W/prot/.done" || { echo "!! probe protection failed (see $LOG/celeba_rev_protect.log)"; exit 1; }
fi
python - "$W" <<'PY'
import json, os, sys
W = sys.argv[1]; meta = json.load(open(f'{W}/probes.json')); n = 0
for key, (c, stem, _) in meta.items():
    src = os.path.join(W, 'prot', key, stem + '.png')
    if not os.path.exists(src): continue
    os.makedirs(os.path.join(W, 'test', c), exist_ok=True)
    d = os.path.join(W, 'test', c, stem + '.png')
    if not os.path.lexists(d): os.symlink(src, d)
    n += 1
print(f'reversed probes mapped back to their true folders: {n}/{len(meta)}')
PY

echo "[$(ts)] 5/5 scoring our victims"
for a in convnext_base resnet101 vgg16 efficientnet_b0 mobilenet_v3_large dinov2_vitb14; do
  v=$RUNS/victim_${VICT}_$a; o=$W/eval_$a.json
  [ -f "$o" ] && { echo "[skip] $a"; continue; }
  [ -f "$v/model.pt" ] || { echo "!! missing $v/model.pt"; continue; }
  python -W ignore eval.py --model "$v/model.pt" --ref "$RUNS/prot_$VICT/train" --arch $a --probe reverse="$W/test" \
      --subset "$MINORS" --out "$o" --device cuda:$GPU > "$LOG/celeba_rev_eval_$a.log" 2>&1 \
    && echo "  [$(ts)] $a done" || { echo "!! eval $a failed (see $LOG/celeba_rev_eval_$a.log)"; exit 1; }
done

python - "$RUNS" "$VICT" <<'PY' | tee "$W/SUMMARY.txt"
import json, sys
R, V = sys.argv[1:3]; n = 1305
try:
    from scipy.stats import fisher_exact
except Exception:
    fisher_exact = None
def J(f):
    try: return json.load(open(f))
    except Exception: return {}
b = J(f'{R}/celeba_attacker_data/build.json'); am = J(f'{R}/attacker_celeba/results.json')
print('*****  PRINT FOR ME  *****')
print(f'attacker: CelebA {b.get("identities")} identities (min imgs {b.get("min_imgs")}, tau {b.get("tau")}), '
      f'train {b.get("train")}, val acc {am.get("val_acc", float("nan")):.1f}%')
print(f'{"victim":20}{"PRISMA":>8}{"reversed":>10}{"gain":>7}{"p(rev>PRISMA)":>15}{"minors":>8}')
for a in ['convnext_base', 'resnet101', 'vgg16', 'efficientnet_b0', 'mobilenet_v3_large', 'dinov2_vitb14']:
    base = J(f'{R}/victim_{V}_{a}/results.json').get('clean_test_acc'); e = J(f'{R}/reverse_celeba_{V}/eval_{a}.json')
    r = e.get('reverse_acc')
    if base is None or r is None: print(f'{a:20} missing'); continue
    p = ''
    if fisher_exact:
        k0, k1 = round(base * n / 100), round(r * n / 100)
        p = f'{fisher_exact([[k1, n - k1], [k0, n - k0]], alternative="greater")[1]:.1e}'
    print(f'{a:20}{base:>8.1f}{r:>10.1f}{r - base:>+7.1f}{p:>15}{e.get("reverse_acc_subset", float("nan")):>8.1f}')
print('reference: ConvNeXt trained on clean images 77.9; DINOv2 69.2')
print('*****')
PY
echo "[$(ts)] done; summary in $W/SUMMARY.txt"
