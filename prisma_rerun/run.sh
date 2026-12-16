#!/usr/bin/env bash
# PRISMA re-run driver. Usage:  bash run.sh <phase>
#   smoke      2-minute end-to-end check on a handful of images (run this first)
#   surrogate  Stage-1 surrogate ConvNeXt on clean data (also gives the unprotected baseline)
#   targets    Stage-1 target vectors (NTIC=1, as in Target Vectors.ipynb)
#   protect    Stage 2, published vs corrected, both GPUs in parallel (train + val splits)
#   victims    train ConvNeXt victims on each protected set, evaluate on clean probes, quality metrics
#   ablation   no-momentum / no-smoothing / no-augment for the mode given in MODE (default: published)
set -euo pipefail
cd "$(dirname "$0")"
DATA=${DATA:-$HOME/PRISMA/PRISMA_data}
RUNS=${RUNS:-$HOME/PRISMA/runs}
MINORS=${MINORS:-$HOME/PRISMA/minors.txt}
MODE=${MODE:-published}
mkdir -p "$RUNS"
SUB=$([ -f "$MINORS" ] && echo "--subset $MINORS" || true)

protect_set () {   # name gpu extra-args...
  local name=$1 gpu=$2; shift 2
  for s in train val; do
    python protect.py --model "$RUNS/surrogate/model.pt" --targets "$RUNS/targets_ntic1.pth" \
      --src "$DATA/$s" --dst "$RUNS/prot_$name/$s" --device cuda:$gpu "$@"
  done
}

victim () {        # name gpu
  local name=$1 gpu=$2
  python train_fr.py --train "$RUNS/prot_$name/train" --val "$RUNS/prot_$name/val" \
    --probe clean_test="$DATA/test" $SUB --arch convnext_base --out "$RUNS/victim_$name" --device cuda:$gpu
  python metrics.py --clean "$DATA/train" --prot "$RUNS/prot_$name/train" \
    --out "$RUNS/prot_$name/metrics_train.json" --device cuda:$gpu
}

case "${1:-}" in
  smoke)
    S=$RUNS/smoke; mkdir -p $S
    python train_fr.py --train "$DATA/val" --val "$DATA/val" --probe t="$DATA/test" $SUB --epochs 1 --out $S/sur --device cuda:0
    python targets.py --model $S/sur/model.pt --train "$DATA/val" --out $S/t.pth --device cuda:0
    for m in published corrected; do
      python protect.py --model $S/sur/model.pt --targets $S/t.pth --src "$DATA/val" --dst $S/p_$m \
        --mode $m --limit 32 --max-steps 30 --device cuda:0
    done
    python metrics.py --clean "$DATA/val" --prot $S/p_corrected --out $S/m.json --device cuda:0 --workers 4
    echo "SMOKE OK" ;;
  surrogate)
    python train_fr.py --train "$DATA/train" --val "$DATA/val" --probe clean_test="$DATA/test" $SUB \
      --arch convnext_base --out "$RUNS/surrogate" --device cuda:0 ;;
  targets)
    python targets.py --model "$RUNS/surrogate/model.pt" --train "$DATA/train" --ntic 1 \
      --out "$RUNS/targets_ntic1.pth" --device cuda:0 ;;
  protect)
    protect_set published 0 --mode published > "$RUNS/protect_published.log" 2>&1 &
    protect_set corrected 1 --mode corrected > "$RUNS/protect_corrected.log" 2>&1 &
    wait ;;
  victims)
    victim published 0 > "$RUNS/victim_published.log" 2>&1 &
    victim corrected 1 > "$RUNS/victim_corrected.log" 2>&1 &
    wait ;;
  ablation)
    ( protect_set ${MODE}_nomom 0 --mode $MODE --no-momentum && victim ${MODE}_nomom 0 ) > "$RUNS/abl_nomom.log" 2>&1 &
    ( protect_set ${MODE}_nosmooth 1 --mode $MODE --no-smoothing && victim ${MODE}_nosmooth 1 ) > "$RUNS/abl_nosmooth.log" 2>&1 &
    wait
    ( protect_set ${MODE}_noaug 0 --mode $MODE --no-augment && victim ${MODE}_noaug 0 ) > "$RUNS/abl_noaug.log" 2>&1
    ;;
  *) echo "usage: bash run.sh smoke|surrogate|targets|protect|victims|ablation"; exit 1 ;;
esac
