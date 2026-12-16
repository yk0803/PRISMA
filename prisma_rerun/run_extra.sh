#!/usr/bin/env bash
# Extra units on GPU 2 (cuda:1), same .done markers as run_hvsm.sh, so the main chain skips them later.
set -uo pipefail; export PYTHONUNBUFFERED=1; cd "$(dirname "$0")"
R=$HOME/PRISMA/runs; D=$HOME/PRISMA/PRISMA_data; M=$HOME/PRISMA/minors.txt; LOG=$R/logs/hvsm; mkdir -p $LOG
PA="--mode corrected --stop psnrhvsm --hvsm-thr 37.5"; SUR=$R/surrogate/model.pt
unit () { local m=$1; shift; local n; n=$(basename "$m")
  [ -f "$m/.done" ] && { echo "[skip] $n"; return 0; }; mkdir -p "$m"; echo ">> $(date +%H:%M) START $n"
  stdbuf -oL -eL "$@" --device cuda:1 2>&1 | stdbuf -oL tee "$LOG/$n.log" | sed "s/^/[$n] /"
  [ "${PIPESTATUS[0]}" -eq 0 ] && { touch "$m/.done"; echo ">> $(date +%H:%M) DONE $n"; } || { echo "!! FAILED $n"; return 1; }; }
case "$1" in
 aug) unit $R/aug_robust_hvsm python aug_robust.py --model $SUR --targets $R/targets_ntic2.pth \
        --set clean=$D/train --set full=$R/prot_hvsm/train --set noaug=$R/prot_hvsm_noaug/train --out $R/aug_robust_hvsm/result.json ;;
 ntic1) P=$R/prot_hvsm_ntic1
   unit $P/train python protect.py --model $SUR --targets $R/targets_ntic1.pth --src $D/train --dst $P/train $PA &&
   unit $P/val   python protect.py --model $SUR --targets $R/targets_ntic1.pth --src $D/val   --dst $P/val   $PA &&
   unit $R/victim_hvsm_ntic1 python train_fr.py --arch convnext_base --train $P/train --val $P/val --out $R/victim_hvsm_ntic1 \
        --probe clean_test=$D/test --probe prot_train=$P/train --subset $M --workers 4 ;;
esac
