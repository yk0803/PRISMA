#!/usr/bin/env bash
# Full PRISMA revision campaign. Resumable: every unit writes runs/<name>/.done and is skipped if present,
# so a crash or re-launch never redoes finished work. Two GPUs used by splitting job lists into two chains.
#
#   bash run_all.sh <mode> <phase>
#     mode  = corrected | published      (D1: corrected is the primary basis)
#     phase = A B C D E all               (default: all)
#
# Prereqs already on disk from the first run: runs/surrogate/model.pt, runs/targets_ntic1.pth,
#   runs/prot_<mode>/{train,val}, runs/victim_<mode> (ConvNeXt).
set -uo pipefail
export PYTHONUNBUFFERED=1   # so python progress prints stream live into the main log, not buffered
cd "$(dirname "$0")"
DATA=${DATA:-$HOME/PRISMA/PRISMA_data}
RUNS=${RUNS:-$HOME/PRISMA/runs}
MINORS=${MINORS:-$HOME/PRISMA/minors.txt}
MODE=${1:-corrected}
PHASE=${2:-all}
SUR=$RUNS/surrogate/model.pt
TGT=$RUNS/targets_ntic1.pth
P=$RUNS/prot_$MODE
LOG=$RUNS/logs; mkdir -p "$LOG"
ARCHES=(convnext_base resnet101 vgg16 efficientnet_b0 mobilenet_v3_large vit_b_16)
SUB="--subset $MINORS"

# unit <marker_dir> <gpu> <command...> : run only if not already done; mark on success.
# Streams the command's live output into THIS window (the main log), tagged [name gN],
# and also keeps a copy in $LOG/<name>.log. PIPESTATUS[0] captures the real command exit code.
unit () { local m=$1 g=$2; shift 2
  local name; name=$(basename "$m")
  if [ -f "$m/.done" ]; then echo "[skip] $name"; return 0; fi
  mkdir -p "$m"
  echo ">> $(date +%H:%M) gpu$g START $name"
  stdbuf -oL -eL "$@" --device cuda:$g 2>&1 | stdbuf -oL tee "$LOG/$name.log" | stdbuf -oL sed "s/^/[$name g$g] /"
  if [ "${PIPESTATUS[0]}" -eq 0 ]; then touch "$m/.done"; echo ">> $(date +%H:%M) gpu$g DONE  $name"
  else echo "!! FAILED $name (see $LOG/$name.log)"; fi
}
# run two chains, one per GPU. Args: name of a bash array of ';'-separated 'marker|cmd' strings
chain () { local gpu=$1; shift; for spec in "$@"; do IFS='|' read -r m c <<<"$spec"; unit "$m" "$gpu" $c; done; }

victim () { # arch prot_root out probe=... [extra]
  local arch=$1 proot=$2 out=$3; shift 3
  echo python train_fr.py --arch "$arch" --train "$proot/train" --val "$proot/val" --out "$out" $SUB "$@"
}

phase_A () { # 6 victims on prot_<mode>, + quality metrics once
  local L=() R=()
  for i in "${!ARCHES[@]}"; do
    a=${ARCHES[$i]}; spec="$RUNS/victim_${MODE}_$a|$(victim $a $P $RUNS/victim_${MODE}_$a --probe clean_test=$DATA/test)"
    if [ $((i%2)) -eq 0 ]; then L+=("$spec"); else R+=("$spec"); fi
  done
  # ConvNeXt victim already exists as runs/victim_<mode>; alias its marker
  [ -f "$RUNS/victim_$MODE/results.json" ] && mkdir -p "$RUNS/victim_${MODE}_convnext_base" && \
     cp -n "$RUNS/victim_$MODE"/* "$RUNS/victim_${MODE}_convnext_base/" 2>/dev/null; \
     [ -f "$RUNS/victim_${MODE}_convnext_base/results.json" ] && touch "$RUNS/victim_${MODE}_convnext_base/.done"
  chain 0 "${L[@]}" & chain 1 "${R[@]}" & wait
  unit "$P/metrics" 0 python metrics.py --clean "$DATA/train" --prot "$P/train" --out "$P/metrics_train.json" || true
  touch "$P/metrics/.done"
}

phase_B () { # ablation: no-momentum / no-smoothing / no-augment -> protect + ConvNeXt victim
  declare -A FLAG=( [nomom]=--no-momentum [nosmooth]=--no-smoothing [noaug]=--no-augment )
  local L=() R=(); local i=0
  for v in nomom nosmooth noaug; do
    pr=$RUNS/prot_${MODE}_$v
    pcmd="python protect.py --model $SUR --targets $TGT --src $DATA/train --dst $pr/train --mode $MODE ${FLAG[$v]}"
    vcmd="python protect.py --model $SUR --targets $TGT --src $DATA/val --dst $pr/val --mode $MODE ${FLAG[$v]}"
    spec="$pr/_prot|bash -c '$pcmd --device cuda:GPU && $vcmd'"   # placeholder GPU handled below
    # we run protect then victim as a small sequential sub-chain per variant
    if [ $((i%2)) -eq 0 ]; then L+=("$v"); else R+=("$v"); fi; i=$((i+1))
  done
  _abl () { local g=$1; shift; for v in "$@"; do pr=$RUNS/prot_${MODE}_$v
      unit "$pr/train" $g python protect.py --model $SUR --targets $TGT --src $DATA/train --dst $pr/train --mode $MODE ${FLAG[$v]}
      unit "$pr/val"   $g python protect.py --model $SUR --targets $TGT --src $DATA/val   --dst $pr/val   --mode $MODE ${FLAG[$v]}
      unit "$RUNS/victim_${MODE}_$v" $g python train_fr.py --arch convnext_base --train $pr/train --val $pr/val --out $RUNS/victim_${MODE}_$v --probe clean_test=$DATA/test $SUB
      unit "$pr/metrics" $g python metrics.py --clean $DATA/train --prot $pr/train --out $pr/metrics_train.json; done; }
  _abl 0 "${L[@]}" & _abl 1 "${R[@]}" & wait
}

phase_C () { # alpha / eps / NTIC sweeps -> ConvNeXt victim
  _sweep () { local g=$1; shift; for spec in "$@"; do IFS='#' read -r name pa pe tgt <<<"$spec"
      pr=$RUNS/prot_${MODE}_$name
      unit "$pr/train" $g python protect.py --model $SUR --targets $tgt --src $DATA/train --dst $pr/train --mode $MODE --alpha $pa --eps $pe
      unit "$pr/val"   $g python protect.py --model $SUR --targets $tgt --src $DATA/val   --dst $pr/val   --mode $MODE --alpha $pa --eps $pe
      unit "$RUNS/victim_${MODE}_$name" $g python train_fr.py --arch convnext_base --train $pr/train --val $pr/val --out $RUNS/victim_${MODE}_$name --probe clean_test=$DATA/test $SUB; done; }
  # NTIC target files
  unit "$RUNS/t_ntic2" 0 python targets.py --model $SUR --train $DATA/train --ntic 2 --out $RUNS/targets_ntic2.pth
  unit "$RUNS/t_ntic5" 1 python targets.py --model $SUR --train $DATA/train --ntic 5 --out $RUNS/targets_ntic5.pth
  wait
  A2=0.00784313725; A1=0.00392156862; A4=0.01568627451; E8=0.03137254901; E4=0.01568627451; E12=0.04705882352
  L=( "a1#$A1#$E8#$TGT" "e4#$A2#$E4#$TGT" "ntic2#$A2#$E8#$RUNS/targets_ntic2.pth" )
  R=( "a4#$A4#$E8#$TGT" "e12#$A2#$E12#$TGT" "ntic5#$A2#$E8#$RUNS/targets_ntic5.pth" )
  _sweep 0 "${L[@]}" & _sweep 1 "${R[@]}" & wait
}

phase_D () { # minors scenario (6 victims) + leakage fractions (ConvNeXt)
  SC=$RUNS/scenario; mkdir -p "$SC"
  # dataset builders are CPU-only (symlinks); run them directly, NOT through unit() (which appends --device)
  _build () { local out=$1; shift
    if [ -f "$out/.built" ]; then echo "skip build $(basename "$out")"; return 0; fi
    echo ">> $(date +%H:%M) build $(basename "$out")"
    if "$@" --out "$out" >"$LOG/build_$(basename "$out").log" 2>&1; then touch "$out/.built";
    else echo "!! build FAILED $(basename "$out") (see $LOG/build_$(basename "$out").log)"; return 1; fi; }

  _build "$SC/minors" python build_scenario.py --mode minors --clean "$DATA" --prot "$P" --minors "$MINORS"
  local L=() R=()
  for i in "${!ARCHES[@]}"; do a=${ARCHES[$i]}; if [ $((i%2)) -eq 0 ]; then L+=("$a"); else R+=("$a"); fi; done
  _minv () { local g=$1; shift; for a in "$@"; do
      unit "$RUNS/victim_${MODE}_minors_$a" $g python train_fr.py --arch $a --train "$SC/minors/train" --val "$SC/minors/val" --out "$RUNS/victim_${MODE}_minors_$a" --probe clean_test=$DATA/test $SUB; done; }
  _minv 0 "${L[@]}" & _minv 1 "${R[@]}" & wait

  for f in 0.0 0.05 0.15 0.20 0.50 0.80; do pct=$(python -c "print(int($f*100))")
    _build "$SC/f$pct" python build_scenario.py --mode fraction --frac $f --clean "$DATA" --prot "$P" --minors "$MINORS"; done
  _frac () { local g=$1; shift; for pct in "$@"; do
      unit "$RUNS/victim_${MODE}_f$pct" $g python train_fr.py --arch convnext_base --train "$SC/f$pct/train" --val "$SC/f$pct/val" --out "$RUNS/victim_${MODE}_f$pct" --probe clean_test=$DATA/test $SUB; done; }
  _frac 0 0 15 50 & _frac 1 5 20 80 & wait
}

phase_E () { # reverse attack: protect the probe set with the same targets, re-evaluate every victim
  RT=$RUNS/reverse_${MODE}
  unit "$RT/test" 0 python protect.py --model $SUR --targets $TGT --src $DATA/test --dst $RT/test --mode $MODE
  for a in "${ARCHES[@]}"; do v=$RUNS/victim_${MODE}_$a
    [ -f "$v/model.pt" ] && unit "$RUNS/reverse_${MODE}_$a" 0 \
      python eval.py --model $v/model.pt --ref $P/train --arch $a \
        --probe reverse=$RT/test --subset $MINORS --out $RUNS/reverse_${MODE}_$a/eval.json; done
}

case "$PHASE" in
  A) phase_A;; B) phase_B;; C) phase_C;; D) phase_D;; E) phase_E;;
  all) phase_A; phase_B; phase_C; phase_D; phase_E;;
  *) echo "phase must be A B C D E or all"; exit 1;;
esac
python collect.py "$RUNS" | tail -40
echo "CAMPAIGN PHASE '$PHASE' (mode=$MODE) COMPLETE"
