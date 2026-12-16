#!/usr/bin/env bash
# LowKey with align_corners=True, everything else as before.
# The ORIGINAL scripts (lowkey_full.sh, facenet_baselines.sh, run_dino_baselines.sh, minors_baselines.sh, leakage_baselines.sh,
# crop_quality.sh, run_runtime.sh, mcnemar_minors.py) are run unchanged, with HOME pointed at a shadow home whose PRISMA/runs is
# a NEW folder (runs/final/lowkey_final/runs). Existing results are never written. Resumable: rerun the same command.
set -uo pipefail
RH=$HOME; C=$RH/PRISMA/prisma_rerun; R=$RH/PRISMA/runs; D=$RH/PRISMA/PRISMA_data; M=$RH/PRISMA/minors.txt; LK=$RH/PRISMA/lowkey_src
PY=$RH/miniconda3/bin/python; KIT=$(cd "$(dirname "$0")" && pwd)
LF=$R/final/lowkey_final; V=$LF/runs; FH=$LF/home; ST=$LF/state; LOG=$LF/logs
GPUS=${GPUS:-"0 1"}; WORKERS=${WORKERS:-6}; GA=${GA:-1}; GB=${GB:-0}
export PATH=$RH/miniconda3/bin:$PATH PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore LK_AC=1 PYTHONPATH=$KIT/site${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$V/logs" "$V/facenet" "$V/runtime" "$ST" "$LOG" "$FH/PRISMA" "$LF/preds" "$LF/figures"
ts () { date '+%Y-%m-%d %H:%M:%S'; }
# ---- shadow home: same data, code, models and caches; runs -> the new folder
for x in PRISMA_data minors.txt lowkey_src prisma_rerun; do ln -sfn "$RH/PRISMA/$x" "$FH/PRISMA/$x"; done
ln -sfn "$V" "$FH/PRISMA/runs"
for x in miniconda3 .cache .local .config .torch .keras; do [ -e "$RH/$x" ] && ln -sfn "$RH/$x" "$FH/$x"; done
# ---- read-only links to existing inputs the scripts need (PRISMA/Fawkes/unprotected); prot_fawkes_mid deliberately NOT linked,
#      so the baseline scripts skip Fawkes instead of retraining it
for x in prot_hvsm prot_fawkes surrogate targets_ntic2.pth victim_clean_facenet_ir victim_hvsm_facenet_ir victim_fawkes_mid_facenet_ir \
         victim_corrected_minors_convnext_base victim_corrected_facenet_ir; do [ -e "$R/$x" ] && ln -sfn "$R/$x" "$V/$x"; done
for x in clean hvsm prisma fawkes_mid; do [ -e "$R/facenet/$x.json" ] && ln -sfn "$R/facenet/$x.json" "$V/facenet/$x.json"; done
for x in src flat subset.txt; do [ -e "$R/runtime/$x" ] && ln -sfn "$R/runtime/$x" "$V/runtime/$x"; done
[ -f "$V/runtime/times.txt" ] || grep -v '^lowkey ' "$R/runtime/times.txt" > "$V/runtime/times.txt"
job () { local n=$1 tot=$2; shift 2
  [ -f "$ST/$n.done" ] && { echo "[skip] $n"; return 0; }
  printf '{"job":"%s","status":"running","start":"%s","total":"%s","log":"%s"}\n' "$n" "$(ts)" "$tot" "$LOG/$n.log" > "$ST/$n.json"
  echo ">> $(ts) START $n"
  ( cd "$C" && stdbuf -oL -eL "$@" ) > "$LOG/$n.log" 2>&1; local rc=$?
  if [ $rc -eq 0 ]; then touch "$ST/$n.done"; sed -i 's/"running"/"done"/' "$ST/$n.json"; echo ">> $(ts) DONE  $n"
  else sed -i 's/"running"/"failed"/' "$ST/$n.json"; echo "!! $(ts) FAILED $n (exit $rc): $(tail -3 "$LOG/$n.log" | tr '\n' ' ')"; fi
  return $rc; }
SH="env HOME=$FH"
echo "== LowKey run $(ts) | workers $WORKERS on GPUs $GPUS | lane A cuda:$GA, lane B cuda:$GB | new results in $V"
# ---- 0. the setting is active in every python started from here
job L0_check "1" "$PY" -c "
import torch, torch.nn.functional as F
t = torch.eye(2, 3)[None]; a = F.affine_grid(t, (1, 1, 4, 4)); b = F.affine_grid(t, (1, 1, 4, 4), align_corners=True)
assert getattr(F, '_lk_ac', False) and torch.equal(a, b), 'align_corners setting not active'
print('== align_corners=True active for affine_grid/grid_sample when not passed explicitly')" || exit 1
# ---- 1. protect val, then train: same command as lowkey_full.sh step 1, new destination
protect () { local s=$1 PL=$V/prot_lowkey
  local NSRC; NSRC=$(find "$D/$s" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l)
  local G=($GPUS) i
  for i in $(seq 0 $((WORKERS - 1))); do g=${G[$(( i % ${#G[@]} ))]}
    CUDA_VISIBLE_DEVICES=$g python -W ignore lowkey_protect.py --src "$D/$s" --dst "$PL/$s" --supp "$LK/supp material" --models "$LK/models" \
      --shard $i --nshards $WORKERS > "$LOG/protect_${s}_s$i.log" 2>&1 & done
  local t0; t0=$(date +%s)
  while [ -n "$(jobs -r)" ]; do sleep 15; n=$(find "$PL/$s" -name '*.png' ! -name '*.tmp.png' 2>/dev/null | wc -l)
    el=$(( $(date +%s) - t0 )); echo "  [lowkey $s] $n/$NSRC  elapsed $((el / 60)) min"; done
  wait; n=$(find "$PL/$s" -name '*.png' ! -name '*.tmp.png' | wc -l)
  grep -h "Traceback\|Error" "$LOG"/protect_${s}_s*.log | head -5
  [ "$n" -eq "$NSRC" ] && { mkdir -p "$PL/$s"; touch "$PL/$s/.done"; echo "  lowkey $s complete: $n images"; } || { echo "!! lowkey $s: $n/$NSRC"; return 1; }; }
export -f protect; export C D LK V LOG WORKERS GPUS
for s in val train; do [ -f "$V/prot_lowkey/$s/.done" ] && echo "[skip] protect $s" || { echo ">> $(ts) protect $s"; ( cd "$C" && protect $s ) || exit 1; }; done
# ---- 2. gate: the new images must fool IR-50 through a standard (cv2) aligned crop before any victim is trained
job L2_gate "200 images" "$PY" -W ignore "$C/lit_h/h_lowkey.py" cos --supp "$LK/supp material" --models "$LK/models" --data "$D" --runs "$R" \
    --out "$LF/gate" --device cuda:0 --list "$R/lit_checks/H/list200.txt" lowkey_final="$V/prot_lowkey/train" || exit 1
"$PY" - "$LF/gate/cos_200.json" <<'PYEOF' || { echo "!! GATE FAILED: the re-protected images do not fool IR-50 through a cv2 crop; stopping before any training"; exit 1; }
import json, sys, numpy as np
j = json.load(open(sys.argv[1]))['sets']['lowkey_final']
for k, v in j.items(): print(f"   gate {k:12s} LowKey pipeline median {np.median(v['lowkey_feed']):.3f}   cv2 crop median {np.median(v['standard_feed']):.3f}")
sys.exit(0 if np.median(j['ir50_evolve']['standard_feed']) < 0.5 else 1)
PYEOF
# ---- 3. everything downstream, two lanes
laneA () {
  job LA_lowkey_full "5 victims + quality" $SH GPU=$GA bash "$C/lowkey_full.sh"
  job LA_crop_quality "crops" $SH GPU=$GA PRISMA_PROT="$R/prot_hvsm/train" bash "$C/crop_quality.sh"
  job LA_ir50 "images" env CUDA_VISIBLE_DEVICES=$GA "$PY" -W ignore "$C/lit_checks/ir50_match.py" --supp "$LK/supp material" --models "$LK/models" \
      --data "$D" --minors "$M" --out "$LF/ir50" --device cuda:0 clean="$D/train" lowkey_final="$V/prot_lowkey/train"
  job LA_dino "epochs" $SH bash "$C/run_dino_baselines.sh"
}
laneB () {
  job LB_facenet "frozen + fine-tuned" $SH GPU=$GB bash "$C/facenet_baselines.sh"
  job LB_minors "5 victims + reverse" $SH GPU=$GB bash "$C/minors_baselines.sh"
  job LB_leakage "5 victims" $SH GPU=$GB bash "$C/leakage_baselines.sh"
  job LB_mcnemar_minors "5 victims" $SH "$PY" "$C/mcnemar_minors.py"
}
laneA & laneB & wait
# ---- 4. per-probe predictions for the 6 new victims (checked against their saved accuracy) and McNemar
for a in convnext_base resnet101 vgg16 efficientnet_b0 mobilenet_v3_large dinov2_vitb14; do
  job "L4_pred_$a" "1305 probes" "$PY" -W ignore "$C/settle/per_probe.py" --model "$V/victim_lowkey_$a/model.pt" --arch $a --ref "$D/train" \
      --probe "$D/test" --out "$LF/preds/all_lowkey_$a" --check-json "$V/victim_lowkey_$a/results.json" --check-key clean_test_acc --device cuda:$GA; done
P=$R/settle/preds; PAIRS=()
for a in convnext_base resnet101 vgg16 efficientnet_b0 mobilenet_v3_large dinov2_vitb14; do
  u=clean_$a; PAIRS+=("$P/all_hvsm_$a|all_lowkey_$a|$a: PRISMA vs LowKey" "all_lowkey_$a|$P/$u|$a: LowKey vs unprotected"
                      "all_lowkey_$a|$P/all_lowkey_$a|$a: LowKey vs earlier run"); done
rm -f "$ST/L4_mcnemar.done"; job L4_mcnemar "pairs" "$PY" "$C/audit/pair_mcnemar.py" "$LF/preds" "$LF/mcnemar_main.json" "${PAIRS[@]}"
job L4_facenet_ft "4 victims" "$PY" -W ignore "$C/final/final_facts.py" facenet --code "$C" --data "$D" --runs "$V" --minors "$M" --out "$LF/facenet_ft" --device cuda:$GA
# ---- 5. figures: same 8 faces and settings as make_final_figures.sh, LowKey row from the new images
FACES=("Denzel Washington/8" "Miranda Cosgrove/96" "Kit Harington/6" "Chloe Grace Moretz/262" "Jaden Smith/37" "Ava Marie Foley/177" "Camilla Sletten/91" "Irrfan Khan/1")
ROWS=(--row "PRISMA=$R/prot_hvsm/train" --row "LowKey=$V/prot_lowkey/train" --row "Fawkes=$R/prot_fawkes_mid/train")
job L5_fig_images "1" $SH "$PY" "$C/make_visuals.py" --files "${FACES[@]}" "${ROWS[@]}" --crop 1.0 --no-diff --out "$LF/figures/Visual_comparison.pdf"
job L5_fig_heatmap "1" $SH "$PY" "$C/make_visuals.py" --files "${FACES[@]}" "${ROWS[@]}" --crop 1.0 --heatmap --no-orig --map pixel --vmax 12 --min 2 --out "$LF/figures/VC_noise_heatmap.pdf"
# ---- 6. runtime (run_runtime.sh refuses to time while other jobs run; PRISMA/Fawkes steps are skipped, only LowKey is timed)
job L6_runtime "200 images" $SH bash "$C/run_runtime.sh"
rm -f "$ST/L7_summary.done"; job L7_summary "1" "$PY" "$KIT/lowkey_env_summary.py" "$R"
echo "== LowKey finished $(ts)"; touch "$LF/STAGE_LOWKEY_FINISHED"
