#!/usr/bin/env bash
# DINOv2 ViT-B/14 victims on Lowkey- and Fawkes-mid-protected images, same recipe as the PRISMA DINOv2 victim.
set -uo pipefail; export PYTHONUNBUFFERED=1; cd "$(dirname "$0")"
R=$HOME/PRISMA/runs; D=$HOME/PRISMA/PRISMA_data; M=$HOME/PRISMA/minors.txt; LOG=$R/logs/dino_base
VIT="--arch dinov2_vitb14 --lr 1e-5 --weight-decay 0.05 --label-smoothing 0.1 --warmup 2 --cosine --epochs 30 --min-epochs 10 --patience 5"
run () { local m=$1 g=$2 pr=$R/prot_$1 out=$R/victim_${1}_dinov2_vitb14
  [ -f "$out/.done" ] && { echo "[skip] $m"; return 0; }
  for s in train val; do [ -d "$pr/$s" ] || { echo "!! $pr/$s missing"; return 1; }; done
  mkdir -p "$out"; echo ">> $(date +%H:%M) gpu$g START $m"
  stdbuf -oL -eL python train_fr.py $VIT --train $pr/train --val $pr/val --out $out --probe clean_test=$D/test \
    --probe prot_train=$pr/train --subset $M --workers 4 --device cuda:$g 2>&1 | stdbuf -oL tee $LOG/$m.log | sed -u "s/^/[$m g$g] /"
  [ "${PIPESTATUS[0]}" -eq 0 ] && { touch $out/.done; echo ">> $(date +%H:%M) DONE $m"; } || echo "!! FAILED $m (see $LOG/$m.log)"; }
run lowkey 0 & run fawkes_mid 1 & wait
echo "*****  PRINT FOR ME  *****"
python - <<'PY'
import json, os
R = os.path.expanduser('~/PRISMA/runs')
for m in ('hvsm', 'lowkey', 'fawkes_mid'):
    f = f'{R}/victim_{m}_dinov2_vitb14/results.json'
    if os.path.isfile(f):
        d = json.load(open(f)); d = d[-1] if isinstance(d, list) else d
        print(f'{m:11s}', ' '.join(f'{k}={d[k]:.2f}' for k in ('clean_test_acc', 'clean_test_acc_subset', 'val_acc', 'prot_train_acc') if k in d))
    else: print(f'{m:11s} NOT DONE')
PY
echo "*****"
