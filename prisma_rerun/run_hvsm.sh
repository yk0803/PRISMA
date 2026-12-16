#!/usr/bin/env bash
# PRISMA rerun with the per-image PSNR-HVS-M stop (T from calib_hvsm.sh) and NTIC=2, the submitted setting.
# Same structure as run_all.sh (unit/chain, two GPUs, .done markers); writes only to *_hvsm folders, so
# nothing from the earlier runs is touched. Resumable: re-launch skips finished units.
#
#   bash run_hvsm.sh <phase>      phase = A B C D E all   (default all)
#   A  main protection (train+val) + 5 CNN victims + DINOv2 + quality + FaceNet (frozen gallery, fine-tuned)
#   B  ablation, each component on what it is for:
#        momentum      -> protection + ConvNeXt victim + quality
#        smoothing     -> protection + quality (imperceptibility)
#        augmentation  -> protection + quality + aug_robust.py (survival under preprocessing changes, no training)
#   C  parameters: alpha 1,4 / eps 4,12 / NTIC 1,5 -> protection + ConvNeXt victim (main point = alpha 2, eps 8, NTIC 2)
#   D  minors-only (5 CNN victims) + leakage fractions 0/5/15/20/50/80 % (ConvNeXt)
#   E  reverse attacks: bounds given the probe's identity (own surrogate; our surrogate), and the
#      disjoint-data CelebA attacker (celeba_rev.sh, no identity given)
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
DATA=${DATA:-$HOME/PRISMA/PRISMA_data}
RUNS=${RUNS:-$HOME/PRISMA/runs}
MINORS=${MINORS:-$HOME/PRISMA/minors.txt}
PHASE=${1:-all}
TAG=hvsm
T=${T:-37.5}
PA="--mode corrected --stop psnrhvsm --hvsm-thr $T"
SUR=$RUNS/surrogate/model.pt
TGT=$RUNS/targets_ntic2.pth
P=$RUNS/prot_$TAG
LOG=$RUNS/logs/$TAG; mkdir -p "$LOG"
CNN=(convnext_base resnet101 vgg16 efficientnet_b0 mobilenet_v3_large)
VIT="--arch dinov2_vitb14 --lr 1e-5 --weight-decay 0.05 --label-smoothing 0.1 --warmup 2 --cosine --epochs 30 --min-epochs 10 --patience 5"
FN_FLAGS=${FN_FLAGS:-"--arch facenet_ir --img-size 160"}   # must match the clean/PRISMA/LowKey facenet_ir runs
SUB="--subset $MINORS"
grep -q -- "--stop" protect.py || { echo "!! protect.py not patched (patch_protect_hvsm.py)"; exit 1; }
[ -f "$TGT" ] || { echo "!! $TGT missing"; exit 1; }

unit () { local m=$1 g=$2; shift 2
  local name; name=$(basename "$m")
  if [ -f "$m/.done" ]; then echo "[skip] $name"; return 0; fi
  mkdir -p "$m"
  echo ">> $(date +%H:%M) gpu$g START $name"
  stdbuf -oL -eL "$@" --device cuda:$g 2>&1 | stdbuf -oL tee "$LOG/$name.log" | stdbuf -oL sed "s/^/[$name g$g] /"
  if [ "${PIPESTATUS[0]}" -eq 0 ]; then touch "$m/.done"; echo ">> $(date +%H:%M) gpu$g DONE  $name"
  else echo "!! FAILED $name (see $LOG/$name.log)"; return 1; fi
}
prot () { # <out_root> <gpu> <targets.pth> <extra protect args...> : train + val
  local pr=$1 g=$2 tg=$3; shift 3
  unit "$pr/train" $g python protect.py --model $SUR --targets $tg --src $DATA/train --dst $pr/train $PA "$@" || return 1
  unit "$pr/val"   $g python protect.py --model $SUR --targets $tg --src $DATA/val   --dst $pr/val   $PA "$@"
}
qual () { unit "$1/metrics" $2 python metrics.py --clean $DATA/train --prot $1/train --out $1/metrics_train.json --workers 8; }
victim () { # <arch> <prot_root> <out> <gpu> [extra]
  local a=$1 pr=$2 out=$3 g=$4; shift 4
  unit "$out" $g python train_fr.py --arch $a --train $pr/train --val $pr/val --out $out \
      --probe clean_test=$DATA/test --probe prot_train=$pr/train $SUB --workers 4 "$@"
}

phase_A () {
  prot "$P" 0 $TGT || return 1
  qual "$P" 0 &
  ( for a in convnext_base vgg16 mobilenet_v3_large; do victim $a $P $RUNS/victim_${TAG}_$a 0; done ) &
  ( for a in resnet101 efficientnet_b0; do victim $a $P $RUNS/victim_${TAG}_$a 1; done
    unit "$RUNS/victim_${TAG}_dinov2_vitb14" 1 python train_fr.py $VIT --train $P/train --val $P/val \
        --out $RUNS/victim_${TAG}_dinov2_vitb14 --probe clean_test=$DATA/test --probe prot_train=$P/train $SUB --workers 4 ) &
  wait
  unit "$RUNS/facenet/${TAG}_frozen" 0 python facenet_eval.py --gallery $P/train --probe $DATA/test $SUB --out $RUNS/facenet/$TAG.json
  victim facenet_ir $P $RUNS/victim_${TAG}_facenet_ir 0 ${FN_FLAGS#--arch facenet_ir}
  return 0
}

phase_B () {
  ( pr=$RUNS/prot_${TAG}_nomom; prot $pr 0 $TGT --no-momentum && { qual $pr 0; victim convnext_base $pr $RUNS/victim_${TAG}_nomom 0; } ) &
  ( pr=$RUNS/prot_${TAG}_nosmooth
    unit "$pr/train" 1 python protect.py --model $SUR --targets $TGT --src $DATA/train --dst $pr/train $PA --no-smoothing && qual $pr 1
    pr=$RUNS/prot_${TAG}_noaug
    unit "$pr/train" 1 python protect.py --model $SUR --targets $TGT --src $DATA/train --dst $pr/train $PA --no-augment && qual $pr 1 ) &
  wait
  unit "$RUNS/aug_robust_${TAG}" 0 python aug_robust.py --model $SUR --targets $TGT \
      --set clean=$DATA/train --set full=$P/train --set noaug=$RUNS/prot_${TAG}_noaug/train --out $RUNS/aug_robust_${TAG}/result.json
}

phase_C () {
  A1=0.00392156862; A4=0.01568627451; E4=0.01568627451; E12=0.04705882352
  ( prot $RUNS/prot_${TAG}_a1  0 $TGT --alpha $A1 && victim convnext_base $RUNS/prot_${TAG}_a1  $RUNS/victim_${TAG}_a1  0
    prot $RUNS/prot_${TAG}_e4  0 $TGT --eps $E4   && victim convnext_base $RUNS/prot_${TAG}_e4  $RUNS/victim_${TAG}_e4  0
    prot $RUNS/prot_${TAG}_ntic1 0 $RUNS/targets_ntic1.pth && victim convnext_base $RUNS/prot_${TAG}_ntic1 $RUNS/victim_${TAG}_ntic1 0 ) &
  ( prot $RUNS/prot_${TAG}_a4  1 $TGT --alpha $A4 && victim convnext_base $RUNS/prot_${TAG}_a4  $RUNS/victim_${TAG}_a4  1
    prot $RUNS/prot_${TAG}_e12 1 $TGT --eps $E12  && victim convnext_base $RUNS/prot_${TAG}_e12 $RUNS/victim_${TAG}_e12 1
    prot $RUNS/prot_${TAG}_ntic5 1 $RUNS/targets_ntic5.pth && victim convnext_base $RUNS/prot_${TAG}_ntic5 $RUNS/victim_${TAG}_ntic5 1 ) &
  wait
}

phase_D () {
  SC=$RUNS/scenario
  _build () { local out=$1; shift
    [ -f "$out/.built" ] && { echo "skip build $(basename "$out")"; return 0; }
    echo ">> $(date +%H:%M) build $(basename "$out")"
    "$@" --out "$out" > "$LOG/build_$(basename "$out").log" 2>&1 && touch "$out/.built" || { echo "!! build FAILED $(basename "$out")"; return 1; }; }
  _build "$SC/minors_$TAG" python build_scenario.py --mode minors --clean "$DATA" --prot "$P" --minors "$MINORS" || return 1
  ( for a in convnext_base vgg16 mobilenet_v3_large; do victim $a $SC/minors_$TAG $RUNS/victim_${TAG}_minors_$a 0; done ) &
  ( for a in resnet101 efficientnet_b0; do victim $a $SC/minors_$TAG $RUNS/victim_${TAG}_minors_$a 1; done ) &
  wait
  for pct in 5 15 20 50 80; do
    _build "$SC/f${pct}_$TAG" python build_scenario.py --mode fraction --frac "$(python -c "print($pct/100)")" --clean "$DATA" --prot "$P" --minors "$MINORS"; done
  ( for pct in 5 20 80; do victim convnext_base $SC/f${pct}_$TAG $RUNS/victim_${TAG}_f$pct 0; done ) &
  ( for pct in 15 50; do victim convnext_base $SC/f${pct}_$TAG $RUNS/victim_${TAG}_f$pct 1; done ) &
  wait   # 0 % leakage = minors-only ConvNeXt above
}

phase_E () {
  # (1) bound: attacker's own surrogate (= our ConvNeXt victim) with NTIC=2 targets, probe identity given
  AM=$RUNS/victim_${TAG}_convnext_base/model.pt; AT=$RUNS/attacker_$TAG
  unit "$AT/targets" 0 python targets.py --model $AM --train $P/train --ntic 2 --out $AT/targets.pth
  unit "$AT/test" 0 python protect.py --model $AM --targets $AT/targets.pth --src $DATA/test --dst $AT/test $PA
  # (2) bound: our surrogate and targets, probe identity given
  RT=$RUNS/reverse_$TAG
  unit "$RT/test" 1 python protect.py --model $SUR --targets $TGT --src $DATA/test --dst $RT/test $PA
  for a in "${CNN[@]}" dinov2_vitb14; do v=$RUNS/victim_${TAG}_$a; [ -f "$v/model.pt" ] || continue
    unit "$AT/eval_$a" 0 python eval.py --model $v/model.pt --ref $P/train --arch $a --probe reverse=$AT/test $SUB --out $AT/eval_$a/eval.json
    unit "$RT/eval_$a" 1 python eval.py --model $v/model.pt --ref $P/train --arch $a --probe reverse=$RT/test $SUB --out $RT/eval_$a/eval.json
  done
  # (3) disjoint-data attacker (CelebA), no identity given; reuses the attacker model and data from the pilot
  VICT=$TAG STOP_ARGS="--stop psnrhvsm --hvsm-thr $T" GPU=0 bash celeba_rev.sh
}

echo "== run_hvsm.sh phase=$PHASE  T=$T  NTIC=2 ($TGT)  $(date)"
case "$PHASE" in
  A) phase_A;; B) phase_B;; C) phase_C;; D) phase_D;; E) phase_E;;
  all) phase_A || { echo "!! main protection failed; stopping"; exit 1; }; phase_B & phase_C & wait; phase_D; phase_E;;
  *) echo "phase must be A B C D E or all"; exit 1;;
esac
echo "== run_hvsm.sh phase=$PHASE finished $(date)"
