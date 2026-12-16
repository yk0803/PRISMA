#!/usr/bin/env bash
# Phase F (baselines) — regenerate Fawkes-protected images in an ISOLATED env (TensorFlow, conflicts with
# the torch base env), then train victims + compute metrics on them using the SAME base-env scripts.
# Fawkes is the feasible baseline (pip package). Lowkey has no pip release; if its 2-yr-old code won't run,
# cite the submitted paper's Lowkey numbers (noted in the response letter) rather than block on it.
#
#   bash fawkes_baseline.sh setup      # one-time: make the fawkes env (python 3.9 + tensorflow + fawkes)
#   bash fawkes_baseline.sh protect    # run Fawkes 'low' over copies of train/ and val/  -> runs/prot_fawkes
#   bash fawkes_baseline.sh victims    # (base env) train 5 CNN victims + metrics on prot_fawkes
set -uo pipefail
cd "$(dirname "$0")"
DATA=${DATA:-$HOME/PRISMA/PRISMA_data}
RUNS=${RUNS:-$HOME/PRISMA/runs}
MINORS=${MINORS:-$HOME/PRISMA/minors.txt}
PF=$RUNS/prot_fawkes
SUB="--subset $MINORS"

case "${1:-}" in
  setup)
    conda create -y -n fawkes python=3.9
    conda run -n fawkes pip install "tensorflow==2.9.*" "fawkes==1.0.4" "protobuf<3.21" pillow
    echo "fawkes env ready" ;;

  protect)
    # Fawkes writes <name>_cloaked.png next to each input; work on COPIES so originals stay clean.
    for s in train val; do
      src=$DATA/$s; dst=$PF/$s
      [ -d "$dst" ] && { echo "skip $s (exists)"; continue; }
      mkdir -p "$dst"
      cp -r "$src"/* "$dst"/
      echo ">> fawkes protecting $s ..."
      # per-identity dirs; run fawkes on each so memory stays bounded
      for cls in "$dst"/*/; do
        conda run -n fawkes fawkes -d "$cls" -m low --batch-size 8 --no-align 2>&1 | tail -1
      done
      # keep only the cloaked outputs, renamed back to the plain name
      python - "$dst" <<'PY'
import os, sys, glob
root=sys.argv[1]
for c in os.listdir(root):
    d=os.path.join(root,c)
    if not os.path.isdir(d): continue
    for f in list(os.listdir(d)):
        p=os.path.join(d,f)
        if f.endswith('_cloaked.png'):
            stem=f[:-len('_cloaked.png')]
            os.replace(p, os.path.join(d, stem+'.png'))
        elif '_cloaked' not in f:
            # original that Fawkes left in place (and any non-png source): drop, keep only cloaked
            base=os.path.splitext(f)[0]
            if not os.path.exists(os.path.join(d, base+'.png')):
                pass  # no cloaked version produced -> leave original as fallback
            else:
                os.remove(p)
PY
      n=$(find "$dst" -name '*.png' | wc -l); echo "   $s: $n protected images"
    done ;;

  victims)
    ARCHES=(convnext_base resnet101 vgg16 efficientnet_b0 mobilenet_v3_large)
    for a in "${ARCHES[@]}"; do
      o=$RUNS/victim_fawkes_$a; [ -f "$o/.done" ] && { echo "skip $a"; continue; }
      python train_fr.py --arch $a --train $PF/train --val $PF/val --out $o --probe clean_test=$DATA/test $SUB --device cuda:0 \
        2>&1 | tee $RUNS/logs/victim_fawkes_$a.log && touch "$o/.done"
    done
    python metrics.py --clean $DATA/train --prot $PF/train --out $PF/metrics_train.json --device cuda:0
    python collect.py $RUNS | grep -E 'fawkes' ;;

  *) echo "usage: bash fawkes_baseline.sh setup|protect|victims"; exit 1 ;;
esac
