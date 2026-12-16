#!/usr/bin/env bash
# Literature checks A-G. New outputs only, in ~/PRISMA/runs/lit_checks. Resumable: finished jobs are skipped,
# protect.py skips finished images, train_fr.py resumes from ckpt.pt, embeddings and JPEGs are cached.
#   lane 1 (DEV):  F, A, C (mu=1), G
#   lane 2 (DEV2 if set, else after lane 1 on DEV):  C (mu=0), D (PRISMA, then Fawkes)
set -uo pipefail
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
LC=$(cd "$(dirname "$0")" && pwd); CODE=$(dirname "$LC"); export PYTHONPATH=$CODE
R=$HOME/PRISMA/runs; D=$HOME/PRISMA/PRISMA_data; M=$HOME/PRISMA/minors.txt; PY=$HOME/miniconda3/bin/python
LK=${LK:-$HOME/PRISMA/lowkey_src}; DEV=${DEV:-cuda:0}; DEV2=${DEV2:-}; NS=${NS:-2}
L=$R/lit_checks; ST=$L/state; LOG=$L/logs; mkdir -p "$ST" "$LOG" "$L"/{A,C,D,F,G}
SUR=$R/surrogate/model.pt; TG=$R/targets_ntic2.pth; PA="--mode corrected --stop psnrhvsm --hvsm-thr 37.5"
A1=0.00392156862
ts () { date '+%Y-%m-%d %H:%M:%S'; }
miss=0; for p in "$CODE/protect.py" "$CODE/train_fr.py" "$CODE/facenet_eval.py" "$CODE/build_scenario.py" "$SUR" "$TG" \
  "$R/prot_hvsm/train" "$R/prot_hvsm/val" "$R/prot_lowkey/train" "$R/prot_fawkes_mid/train" "$R/prot_fawkes_mid/val" \
  "$R/attacker_celeba/model.pt" "$R/celeba_attacker_data/train" "$LK/supp material/backbone/model_irse.py" \
  "$LK/models/evolve_ir50/backbone_ir50_ms1m_epoch120.pth"; do [ -e "$p" ] || { echo "!! missing $p"; miss=1; }; done
[ $miss -eq 0 ] || { echo "!! fix the paths above (LK=<lowkey folder> overrides the LowKey location)"; exit 1; }
"$PY" "$CODE/audit/make_mifgsm.py" "$CODE/protect.py" "$LC/protect_sign.py" || exit 1

job () { local n=$1 tot=$2; shift 2
  [ -f "$ST/$n.done" ] && { echo "[skip] $n"; return 0; }
  printf '{"job":"%s","status":"running","start":"%s","total":"%s","log":"%s"}\n' "$n" "$(ts)" "$tot" "$LOG/$n.log" > "$ST/$n.json"
  echo ">> $(ts) START $n"
  ( cd "$CODE" && stdbuf -oL -eL "$@" ) > "$LOG/$n.log" 2>&1; local rc=$?
  if [ $rc -eq 0 ]; then touch "$ST/$n.done"; sed -i 's/"running"/"done"/' "$ST/$n.json"; echo ">> $(ts) DONE  $n"
  else sed -i 's/"running"/"failed"/' "$ST/$n.json"; echo "!! $(ts) FAILED $n (exit $rc): $(tail -2 "$LOG/$n.log" | tr '\n' ' ')"; fi
  return $rc; }
prot () { # <job> <dev> <script> <dst> <src> [args]
  local n=$1 dv=$2 sc=$3 dst=$4 src=$5; shift 5
  [ -f "$ST/$n.done" ] && { echo "[skip] $n"; return 0; }
  local i fail=0; for ((i = 0; i < NS; i++)); do job "${n}_s$i" "batches" "$PY" "$sc" --targets "${TGT:-$TG}" --src "$src" --dst "$dst" $PA "$@" --shard $i/$NS --device "$dv" & done
  wait
  for ((i = 0; i < NS; i++)); do [ -f "$ST/${n}_s$i.done" ] || fail=1; done
  [ $fail -eq 0 ] && [ "$(find "$dst" -name '*.png' | wc -l)" -eq "$(find -L "$src" -type f | wc -l)" ] && touch "$ST/$n.done" || { echo "!! $n incomplete"; return 1; }; }
pset () { # <tag> <dev> <out root> <script> [args]: train + val
  local t=$1 dv=$2 o=$3 sc=$4; shift 4
  prot "${t}_train" "$dv" "$sc" "$o/train" "$D/train" "$@" && prot "${t}_val" "$dv" "$sc" "$o/val" "$D/val" "$@"; }
victim () { # <job> <dev> <set root> <arch> <out>
  local n=$1 dv=$2 pr=$3 ar=$4 out=$5
  job "$n" "epochs" "$PY" train_fr.py --arch "$ar" --train "$pr/train" --val "$pr/val" --out "$out" --probe clean_test="$D/test" \
      --probe "prot_train=$pr/train" --subset "$M" --workers 4 --device "$dv" && [ -f "$out/results.json" ] || { rm -f "$ST/$n.done"; return 1; }; }

lane1 () { local dv=$DEV
  job L_F "3973 images" "$PY" "$LC/fcheck.py" "$CODE" "$D" "$R/prot_hvsm/train" "$L/F/fcheck.json"
  # A: FaceNet with minors-only galleries (adults clean, minors protected)
  job L_A_facenet_clean "1" "$PY" -W ignore facenet_eval.py --gallery "$D/train" --probe "$D/test" --subset "$M" --out "$L/A/facenet_minors_clean.json" --device "$dv"
  local m; for m in hvsm:prisma lowkey:lowkey fawkes_mid:fawkes_mid; do
    job "L_A_scen_${m#*:}" "1" "$PY" build_scenario.py --mode minors --clean "$D" --prot "$R/prot_${m%%:*}" --minors "$M" --out "$L/A/scen_${m#*:}" &&
    job "L_A_facenet_${m#*:}" "1" "$PY" -W ignore facenet_eval.py --gallery "$L/A/scen_${m#*:}/train" --probe "$D/test" --subset "$M" \
        --out "$L/A/facenet_minors_${m#*:}.json" --device "$dv"; done
  # A: IR-50 frozen matcher, all-classes and minors-only galleries
  job L_A_ir50 "images" "$PY" -W ignore "$LC/ir50_match.py" --supp "$LK/supp material" --models "$LK/models" --data "$D" --minors "$M" \
      --out "$L/A" --device "$dv" clean="$D/train" prisma="$R/prot_hvsm/train" lowkey="$R/prot_lowkey/train" fawkes_mid="$R/prot_fawkes_mid/train"
  # C: sign step, mu = 1
  pset L_C_mu1 "$dv" "$L/C/prot_sign_mu1" "$LC/protect_sign.py" --model "$SUR" --alpha $A1 --decay 1 && {
    victim L_C_mu1_convnext "$dv" "$L/C/prot_sign_mu1" convnext_base "$L/C/victim_sign_mu1_convnext_base"
    victim L_C_mu1_resnet "$dv" "$L/C/prot_sign_mu1" resnet101 "$L/C/victim_sign_mu1_resnet101"; }
  # G: targets from the CelebA-trained ConvNeXt
  local K; K=$(find "$R/celeba_attacker_data/train" -mindepth 1 -maxdepth 1 -type d | wc -l)
  job L_G_targets "images" "$PY" -W ignore "$LC/targets_celeba.py" --model "$R/attacker_celeba/model.pt" --celeba-train "$R/celeba_attacker_data/train" \
      --train "$D/train" --out "$L/G/targets_celeba.pth" --device "$dv" &&
  TGT=$L/G/targets_celeba.pth pset L_G "$dv" "$L/G/prot_celeba" protect.py --model "$R/attacker_celeba/model.pt" --num-classes "$K" &&
  victim L_G_convnext "$dv" "$L/G/prot_celeba" convnext_base "$L/G/victim_celeba_convnext_base"
}
lane2 () { local dv=${DEV2:-$DEV}
  pset L_C_mu0 "$dv" "$L/C/prot_sign_mu0" "$LC/protect_sign.py" --model "$SUR" --alpha $A1 --decay 0 && {
    victim L_C_mu0_convnext "$dv" "$L/C/prot_sign_mu0" convnext_base "$L/C/victim_sign_mu0_convnext_base"
    victim L_C_mu0_resnet "$dv" "$L/C/prot_sign_mu0" resnet101 "$L/C/victim_sign_mu0_resnet101"; }
  local m q; for m in hvsm fawkes_mid; do for q in 75 10; do
    job "L_D_jpeg_${m}_q$q" "images" "$PY" "$LC/jpeg_set.py" "$R/prot_$m" "$L/D/jpeg_${m}_q$q" $q &&
    victim "L_D_${m}_q$q" "$dv" "$L/D/jpeg_${m}_q$q" convnext_base "$L/D/victim_${m}_q$q"; done; done
}
echo "== lit checks $(ts)  lane 1 on $DEV, lane 2 on ${DEV2:-$DEV (after lane 1)}, $NS shards per protection"
if [ -n "$DEV2" ]; then lane1 & lane2 & wait; else lane1; lane2; fi
rm -f "$ST/L_summary.done"
job L_summary "1" "$PY" "$LC/lit_summary.py" "$R"
echo "== lit checks finished $(ts)"; touch "$L/STAGE_L_FINISHED"
