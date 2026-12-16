#!/usr/bin/env bash
# Momentum audit (stage M). New outputs only, in ~/PRISMA/runs/audit/M. Resumable (finished jobs skipped,
# protect.py skips finished images, train_fr.py resumes from ckpt.pt).
#   lane A (DEV):  proxy validation on the 6 existing variants -> victim-seed replication (seeds 43, 44)
#                  -> full PRISMA alpha=32/255 seed 43 + victims -> (mu, alpha) grid and canonical MI-FGSM on 256 images
#   lane B (DEV2 if set, else after lane A on DEV):
#                  momentum with tiny alpha (equal steps to no-momentum) + victims -> no momentum alpha=32/255 seed 43 + victims
set -uo pipefail
export PYTHONUNBUFFERED=1
AUD=$(cd "$(dirname "$0")" && pwd); CODE=$(dirname "$AUD")
R=$HOME/PRISMA/runs; D=$HOME/PRISMA/PRISMA_data; M=$HOME/PRISMA/minors.txt; PY=$HOME/miniconda3/bin/python
DEV=${DEV:-cuda:0}; DEV2=${DEV2:-}
A=$R/audit; MM=$A/M; ST=$A/state; LOG=$A/logs; PRD=$A/B2/preds; NP=$MM/preds; NS=${NS:-3}; mkdir -p "$ST" "$LOG" "$MM" "$NP"
SUR=$R/surrogate/model.pt; TG=$R/targets_ntic2.pth
PA="--mode corrected --stop psnrhvsm --hvsm-thr 37.5"
VIT="--arch dinov2_vitb14 --lr 1e-5 --weight-decay 0.05 --label-smoothing 0.1 --warmup 2 --cosine --epochs 30 --min-epochs 10 --patience 5"
A2=0.00784313725; A32=0.12549019608; ATINY=0.0003
ts () { date '+%Y-%m-%d %H:%M:%S'; }
for f in protect.py train_fr.py common.py settle/per_probe.py; do [ -f "$CODE/$f" ] || { echo "!! $CODE/$f missing"; exit 1; }; done
for d in surrogate victim_clean_resnet101 victim_clean_vgg16 victim_clean_efficientnet_b0 victim_clean_mobilenet_v3_large victim_clean_dinov2_vitb14; do
  [ -f "$R/$d/model.pt" ] || { echo "!! $R/$d/model.pt missing (clean-trained model needed for the proxy)"; exit 1; }; done
[ -f "$R/targets_ntic2.json" ] || { echo "!! $R/targets_ntic2.json missing"; exit 1; }
"$PY" "$AUD/make_mifgsm.py" "$CODE/protect.py" "$AUD/protect_mifgsm.py" || exit 1

job () { local n=$1 tot=$2; shift 2
  [ -f "$ST/$n.done" ] && { echo "[skip] $n"; return 0; }
  printf '{"job":"%s","status":"running","start":"%s","total":"%s","log":"%s"}\n' "$n" "$(ts)" "$tot" "$LOG/$n.log" > "$ST/$n.json"
  echo ">> $(ts) START $n"
  ( cd "$CODE" && stdbuf -oL -eL "$@" ) > "$LOG/$n.log" 2>&1; local rc=$?
  if [ $rc -eq 0 ]; then touch "$ST/$n.done"; sed -i 's/"running"/"done"/' "$ST/$n.json"; echo ">> $(ts) DONE  $n"
  else sed -i 's/"running"/"failed"/' "$ST/$n.json"; echo "!! $(ts) FAILED $n (exit $rc, see $LOG/$n.log)"; fi
  return $rc; }
prot () { # <job> <dev> <script> <dst> <src> [args]: NS resumable shards on one GPU
  local n=$1 dv=$2 sc=$3 dst=$4 src=$5; shift 5
  [ -f "$ST/$n.done" ] && { echo "[skip] $n"; return 0; }
  local i fail=0; for ((i = 0; i < NS; i++)); do job "${n}_s$i" "images" "$PY" "$sc" --model "$SUR" --targets "$TG" --src "$src" --dst "$dst" $PA "$@" --shard $i/$NS --device "$dv" & done
  wait
  for ((i = 0; i < NS; i++)); do [ -f "$ST/${n}_s$i.done" ] || fail=1; done
  [ $fail -eq 0 ] && [ "$(find "$dst" -name '*.png' | wc -l)" -eq "$(find -L "$src" -type f | wc -l)" ] \
    && touch "$ST/$n.done" || { echo "!! $n incomplete"; return 1; }; }
victim () { # <job> <dev> <prot root> <arch> <out> [extra]
  local n=$1 dv=$2 pr=$3 ar=$4 out=$5; shift 5; local rec="--arch $ar"; [ "$ar" = dinov2_vitb14 ] && rec="$VIT"
  job "$n" "epochs" "$PY" train_fr.py $rec --train "$pr/train" --val "$pr/val" --out "$out" --probe clean_test="$D/test" \
      --probe "prot_train=$pr/train" --subset "$M" --workers 4 --device "$dv" "$@" && [ -f "$out/results.json" ] || { rm -f "$ST/$n.done"; return 1; }; }
pred () { job "$1" "1305 probes" "$PY" -W ignore settle/per_probe.py --model "$2/model.pt" --arch "$3" --ref "$D/train" --probe "$D/test" \
      --out "$NP/$4" --check-json "$2/results.json" --check-key clean_test_acc --tf-cache "$A/transforms.json" --device "$5"; }
proxy () { job "M_proxy_$1" "256 images" "$PY" "$AUD/proxy.py" --code "$CODE" --data "$D" --subset "$MM/subset/subset.txt" --runs "$R" \
      --out "$MM/proxy" --device "$3" "$1=$2"; }
fullset () { # <tag> <dev> <script> [protect args]: full train+val protection, victims on 3 archs, predictions
  local t=$1 dv=$2 sc=$3; shift 3; local P=$MM/prot_$t
  prot "M_${t}_train" "$dv" "$sc" "$P/train" "$D/train" "$@" && prot "M_${t}_val" "$dv" "$sc" "$P/val" "$D/val" "$@" || return 1
  job "M_${t}_logs" "sets" "$PY" "$AUD/log_audit.py" "$MM/logs_$t.json" "$t=$P/train"
  proxy "$t" "$P/train" "$dv"
  local ar; for ar in convnext_base resnet101 dinov2_vitb14; do
    victim "M_${t}_victim_$ar" "$dv" "$P" "$ar" "$MM/victim_${t}_$ar" && pred "M_${t}_pred_$ar" "$MM/victim_${t}_$ar" "$ar" "${t}_$ar" "$dv"; done; }

laneA () {
  local dv=$DEV
  job M_subset "256" "$PY" "$AUD/make_subset.py" "$D/train" "$MM/subset" 256
  # proxy on the clean images and the six existing variants (validated against their victim results in the report)
  proxy clean "$D/train" "$dv"; proxy full "$R/prot_hvsm/train" "$dv"; proxy nomom_a2 "$A/B1/prot_nomom_a2/train" "$dv"
  proxy full_a32 "$A/B1/prot_full_a32/train" "$dv"; proxy nomom_a32 "$R/prot_hvsm_nomom_fair/train" "$dv"
  proxy nosmooth "$R/prot_hvsm_nosmooth/train" "$dv"; proxy noaug "$R/prot_hvsm_noaug/train" "$dv"
  # victim-training seed replication on the existing protected sets
  local s ar v; for v in "full|$R/prot_hvsm" "full_a32|$A/B1/prot_full_a32" "nomom_a32|$R/prot_hvsm_nomom_fair"; do
    for ar in convnext_base resnet101; do for s in 43 44; do
      victim "M_vseed_${v%%|*}_${ar}_s$s" "$dv" "${v#*|}" "$ar" "$MM/vseed/victim_${v%%|*}_${ar}_s$s" --seed $s \
        && pred "M_vseed_pred_${v%%|*}_${ar}_s$s" "$MM/vseed/victim_${v%%|*}_${ar}_s$s" "$ar" "vseed_${v%%|*}_${ar}_s$s" "$dv"; done; done; done
  # protection-seed replication, momentum side (cheap: ~30 steps)
  fullset full_a32s43 "$dv" protect.py --alpha $A32 --seed 43
  # (mu, alpha) grid and canonical MI-FGSM on the fixed 256-image subset (proxy only)
  local g name sc args
  for g in "g_m1_atiny|protect.py|--decay 1 --alpha $ATINY" "g_m1_a2|protect.py|--decay 1 --alpha $A2" "g_m1_a32|protect.py|--decay 1 --alpha $A32" \
           "g_m09_a1.6|protect.py|--decay 0.9 --alpha 0.0062745098" "g_m09_a3.2|protect.py|--decay 0.9 --alpha 0.0125490196" "g_m09_a6.4|protect.py|--decay 0.9 --alpha 0.0250980392" \
           "g_m05_a8|protect.py|--decay 0.5 --alpha 0.0313725490" "g_m05_a16|protect.py|--decay 0.5 --alpha 0.0627450980" "g_m05_a32|protect.py|--decay 0.5 --alpha $A32" \
           "g_m0_a16|protect.py|--decay 0 --alpha 0.0627450980" "g_m0_a32|protect.py|--decay 0 --alpha $A32" "g_m0_a64|protect.py|--decay 0 --alpha 0.2509803922" \
           "g_m1_a2_s43|protect.py|--decay 1 --alpha $A2 --seed 43" "g_m1_a32_s43|protect.py|--decay 1 --alpha $A32 --seed 43" "g_m0_a32_s43|protect.py|--decay 0 --alpha $A32 --seed 43" \
           "s_m1_a0.1|$AUD/protect_mifgsm.py|--decay 1 --alpha 0.000392157" "s_m1_a0.25|$AUD/protect_mifgsm.py|--decay 1 --alpha 0.000980392" \
           "s_m0_a0.1|$AUD/protect_mifgsm.py|--decay 0 --alpha 0.000392157" "s_m0_a0.25|$AUD/protect_mifgsm.py|--decay 0 --alpha 0.000980392"; do
    name=${g%%|*}; sc=${g#*|}; sc=${sc%%|*}; args=${g##*|}
    prot "M_$name" "$dv" "$sc" "$MM/grid/$name" "$MM/subset/src" $args && proxy "$name" "$MM/grid/$name" "$dv"
  done
  job M_grid_logs "sets" bash -c "\"$PY\" \"$AUD/log_audit.py\" \"$MM/logs_grid.json\" \$(for d in $MM/grid/*/; do printf '%s=%s ' \$(basename \$d) \$d; done)"
}
laneB () {
  local dv=${DEV2:-$DEV}
  fullset fulltiny "$dv" protect.py --alpha $ATINY                     # momentum, ~650 steps (equal to no momentum at 32/255)
  fullset nomom_a32s43 "$dv" protect.py --no-momentum --alpha $A32 --seed 43
}
echo "== stage M $(ts)  lane A on $DEV, lane B on ${DEV2:-$DEV (after lane A)}"
if [ -n "$DEV2" ]; then laneA & laneB & wait; else laneA; laneB; fi
PAIRS=(); for ar in convnext_base resnet101 dinov2_vitb14; do E=$PRD; PAIRS+=(
  "fulltiny_$ar|$E/nomom_a32_$ar|$ar: momentum alpha tiny vs no momentum 32/255 (equal steps, both at budget)"
  "fulltiny_$ar|$E/full_$ar|$ar: momentum, alpha tiny vs 2/255"
  "$E/full_a32_$ar|$E/nomom_a32_$ar|$ar: momentum vs none, alpha 32/255, protection seed 42"
  "full_a32s43_$ar|nomom_a32s43_$ar|$ar: momentum vs none, alpha 32/255, protection seed 43"
  "nomom_a32s43_$ar|$E/nomom_a32_$ar|$ar: no momentum 32/255, protection seed 43 vs 42"
  "full_a32s43_$ar|$E/full_a32_$ar|$ar: momentum 32/255, protection seed 43 vs 42"); done
for ar in convnext_base resnet101; do for v in full full_a32 nomom_a32; do PAIRS+=(
  "vseed_${v}_${ar}_s43|$PRD/${v}_$ar|$ar: $v, victim seed 43 vs 42" "vseed_${v}_${ar}_s44|$PRD/${v}_$ar|$ar: $v, victim seed 44 vs 42"); done
  PAIRS+=("vseed_full_a32_${ar}_s43|vseed_nomom_a32_${ar}_s43|$ar: momentum vs none 32/255, victim seed 43"
          "vseed_full_a32_${ar}_s44|vseed_nomom_a32_${ar}_s44|$ar: momentum vs none 32/255, victim seed 44"); done
rm -f "$ST/M_pairs.done" "$ST/M_report.done"
job M_pairs "pairs" "$PY" "$AUD/pair_mcnemar.py" "$NP" "$MM/pairs.json" "${PAIRS[@]}"
job M_report "report" "$PY" "$AUD/m_report.py" "$R" "$A"
echo "== stage M finished $(ts)"; touch "$A/STAGE_M_FINISHED"
