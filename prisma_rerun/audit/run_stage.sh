#!/usr/bin/env bash
# Audit jobs. Stage A: read-only code/log/quality/sanity audit + one-batch unit tests + reproduction check.
#             Stage B: reruns for the evaluation audit (single-change ablations on all six victims).
# All outputs in ~/PRISMA/runs/audit (new); nothing existing is modified. Resumable: finished jobs are skipped.
set -uo pipefail
export PYTHONUNBUFFERED=1
STAGE=${1:?stage A or B}
AUD=$(cd "$(dirname "$0")" && pwd); CODE=$(dirname "$AUD")
R=$HOME/PRISMA/runs; D=$HOME/PRISMA/PRISMA_data; M=$HOME/PRISMA/minors.txt
PY=$HOME/miniconda3/bin/python
DEV=${DEV:-cuda:0}                      # one GPU only (nvtop "Device 1")
A=$R/audit; ST=$A/state; LOG=$A/logs; mkdir -p "$ST" "$LOG"
SUR=$R/surrogate/model.pt; TG=$R/targets_ntic2.pth
PA="--mode corrected --stop psnrhvsm --hvsm-thr 37.5"
A32=0.12549019608                       # 32/255, the calibrated no-momentum step
VIT="--arch dinov2_vitb14 --lr 1e-5 --weight-decay 0.05 --label-smoothing 0.1 --warmup 2 --cosine --epochs 30 --min-epochs 10 --patience 5"
ARCHS="convnext_base resnet101 vgg16 efficientnet_b0 mobilenet_v3_large dinov2_vitb14"
ts () { date '+%Y-%m-%d %H:%M:%S'; }
for f in protect.py train_fr.py common.py settle/per_probe.py; do [ -f "$CODE/$f" ] || { echo "!! $CODE/$f missing"; exit 1; }; done
grep -q -- "--shard" "$CODE/protect.py" || { echo "!! protect.py has no --shard (resume) support"; exit 1; }
"$PY" -c "import torch, scipy, psnr_hvsm" || { echo "!! $PY lacks torch/scipy/psnr_hvsm"; exit 1; }

job () { # <name> <total-hint> <command...>   state: $ST/<name>.{json,done}
  local n=$1 tot=$2; shift 2
  [ -f "$ST/$n.done" ] && { echo "[skip] $n"; return 0; }
  printf '{"job":"%s","status":"running","start":"%s","total":"%s","log":"%s"}\n' "$n" "$(ts)" "$tot" "$LOG/$n.log" > "$ST/$n.json"
  echo ">> $(ts) START $n"
  ( cd "$CODE" && stdbuf -oL -eL "$@" ) > "$LOG/$n.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then touch "$ST/$n.done"; sed -i 's/"running"/"done"/' "$ST/$n.json"; echo ">> $(ts) DONE  $n"
  else sed -i 's/"running"/"failed"/' "$ST/$n.json"; echo "!! $(ts) FAILED $n (exit $rc, see $LOG/$n.log)"; fi
  return $rc
}
sprot () { # <job> <dst> <src> [protect args]: 2 resumable shards on $DEV
  local n=$1 dst=$2 src=$3; shift 3
  [ -f "$ST/$n.done" ] && { echo "[skip] $n"; return 0; }
  local fail=0 i
  for i in 0 1; do job "${n}_s$i" "$(find "$src" -type f | wc -l)/2 images" "$PY" protect.py --model "$SUR" --targets "$TG" \
      --src "$src" --dst "$dst" $PA "$@" --shard $i/2 --device "$DEV" & done
  wait || true
  for i in 0 1; do [ -f "$ST/${n}_s$i.done" ] || fail=1; done
  [ $fail -eq 0 ] && [ "$(find "$dst" -name '*.png' | wc -l)" -eq "$(find "$src" -type f | wc -l)" ] && touch "$ST/$n.done" \
    || { echo "!! $n incomplete"; return 1; }
}
victim () { # <job> <prot root> <arch> <out>
  local n=$1 pr=$2 ar=$3 out=$4 rec=""
  [ "$ar" = dinov2_vitb14 ] && rec="$VIT" || rec="--arch $ar"
  job "$n" "epochs" "$PY" train_fr.py $rec --train "$pr/train" --val "$pr/val" --out "$out" \
      --probe clean_test="$D/test" --probe "prot_train=$pr/train" --subset "$M" --workers 4 --device "$DEV" \
    && [ -f "$out/results.json" ] || { rm -f "$ST/$n.done"; return 1; }
}
pred () { # <job> <victim dir> <arch> <out base> [check json] [check key]
  job "$1" "1305 probes" "$PY" -W ignore settle/per_probe.py --model "$2/model.pt" --arch "$3" --ref "$D/train" --probe "$D/test" \
      --out "$4" --check-json "${5:-$2/results.json}" --check-key "${6:-clean_test_acc}" --tf-cache "$A/transforms.json" --device "$DEV"
}

if [ "$STAGE" = A ]; then
  echo "== stage A $(ts) on $DEV"
  # A0 static: full source with line numbers + every line touching the three flags, the stop rule and the cap
  job A0_code "files" bash -c "for f in protect.py common.py targets.py train_fr.py eval.py metrics.py facenet_eval.py lowkey_protect.py aug_robust.py build_scenario.py settle/per_probe.py celeba_rev_prep.py celeba_attacker_data.py celeba_rev.sh run_hvsm.sh run_final.sh run_nomom_fair.sh; do
      [ -f \"\$f\" ] || continue; echo \"===== \$f  (md5 \$(md5sum < \"\$f\" | cut -c1-32))\"; nl -ba \"\$f\"; done > $A/A0_code_dump.txt
    { echo '# flag and rule lines'; grep -n -E 'no_momentum|no_smoothing|no_augment|decay|max_steps|max-steps|hvsm_thr|active|IMAGENET_NORM|Normalize|Resize|gaussian_kernel|conv2d|ColorJitter|RandomRotation|RandomHorizontalFlip|alpha|eps' protect.py;
      echo '# common.py transforms and features'; grep -n -E 'Normalize|Resize|EVAL_TF|TRAIN_TF|def gap_features|def build_model|def image_folder' common.py; } > $A/A0_flags.txt
    wc -l $A/A0_code_dump.txt $A/A0_flags.txt"
  # A1/A2/A3 one-batch unit tests (16 training images), outputs in new folders
  U=$A/A1_unit
  for v in "full|" "nomom_a2|--no-momentum" "nosmooth|--no-smoothing" "noaug|--no-augment" "nomom_a32|--no-momentum --alpha $A32" "full_a32|--alpha $A32"; do
    name=${v%%|*}; fl=${v#*|}
    job "A1_unit_$name" "steps" "$PY" "$AUD/unit_harness.py" --code "$CODE" --out "$U/$name" -- \
        --model "$SUR" --targets "$TG" --src "$D/train" --limit 16 $PA $fl --device "$DEV"
  done
  job A1_unit_report "variants" "$PY" "$AUD/unit_report.py" "$U" "$A/A1_unit_report.json"
  # A2 per-image steps / freeze / final PSNR-HVS-M from the existing logs
  job A2_logs "sets" "$PY" "$AUD/log_audit.py" "$A/A2_log_audit.json" full=$R/prot_hvsm/train nosmooth=$R/prot_hvsm_nosmooth/train \
      noaug=$R/prot_hvsm_noaug/train nomom_a32=$R/prot_hvsm_nomom_fair/train nomom_a2_partial=$R/prot_hvsm_nomom/train \
      e4=$R/prot_hvsm_e4/train e12=$R/prot_hvsm_e12/train a1=$R/prot_hvsm_a1/train a4=$R/prot_hvsm_a4/train ntic1=$R/prot_hvsm_ntic1/train ntic5=$R/prot_hvsm_ntic5/train
  # B3 quality on the saved 8-bit images, luma vs chroma
  job B3_quality "3973 images x 4" "$PY" "$AUD/quality_audit.py" --clean "$D/train" --out "$A/B3_quality.json" --device "$DEV" \
      full=$R/prot_hvsm/train nosmooth=$R/prot_hvsm_nosmooth/train noaug=$R/prot_hvsm_noaug/train nomom_a32=$R/prot_hvsm_nomom_fair/train
  # B4 sanity checks
  job B4_sanity "checks" "$PY" "$AUD/sanity.py" --code "$CODE" --runs "$R" --data "$D" --out "$A/B4_sanity.json" --device "$DEV"
  # A4 reproduction of the main run: first 32 training images, and a retrained ConvNeXt on the main protected set
  job A4_repro_protect "32 images" "$PY" protect.py --model "$SUR" --targets "$TG" --src "$D/train" --dst "$A/A4_repro/prot_train" \
      $PA --limit 32 --device "$DEV"
  job A4_repro_compare "32 images" "$PY" "$AUD/compare_images.py" "$A/A4_repro/prot_train" "$R/prot_hvsm/train" "$A/A4_repro/compare.json"
  victim A4_repro_victim "$R/prot_hvsm" convnext_base "$A/A4_repro/victim_convnext_base"
  pred A4_repro_pred "$A/A4_repro/victim_convnext_base" convnext_base "$A/A4_repro/pred_convnext_base"
  job A4_repro_agree "1305" "$PY" "$AUD/compare_preds.py" "$A/A4_repro/pred_convnext_base.csv" "$R/settle/preds/all_hvsm_convnext_base.csv" "$A/A4_repro/agree.json"
  job A_report "report" "$PY" "$AUD/report.py" "$A" A
  echo "== stage A finished $(ts)"; touch "$A/STAGE_A_FINISHED"
fi

if [ "$STAGE" = B ]; then
  echo "== stage B $(ts) on $DEV"
  B1=$A/B1
  sprot B1_nomom_a2_train "$B1/prot_nomom_a2/train" "$D/train" --no-momentum
  sprot B1_nomom_a2_val   "$B1/prot_nomom_a2/val"   "$D/val"   --no-momentum
  sprot B1_full_a32_train "$B1/prot_full_a32/train" "$D/train" --alpha $A32
  sprot B1_full_a32_val   "$B1/prot_full_a32/val"   "$D/val"   --alpha $A32
  job B1_logs "sets" "$PY" "$AUD/log_audit.py" "$A/B1_log_audit.json" nomom_a2=$B1/prot_nomom_a2/train full_a32=$B1/prot_full_a32/train
  job B1_quality "3973 images x 2" "$PY" "$AUD/quality_audit.py" --clean "$D/train" --out "$A/B1_quality.json" --device "$DEV" \
      nomom_a2=$B1/prot_nomom_a2/train full_a32=$B1/prot_full_a32/train
  # B2 victims: every variant on all six architectures (existing victims are reused read-only)
  declare -A PR=([full]=$R/prot_hvsm [nomom_a32]=$R/prot_hvsm_nomom_fair [nosmooth]=$R/prot_hvsm_nosmooth [noaug]=$R/prot_hvsm_noaug
                 [nomom_a2]=$B1/prot_nomom_a2 [full_a32]=$B1/prot_full_a32)
  declare -A OLD=([full]=victim_hvsm_ [nomom_a32]=victim_hvsm_nomom_fair [nosmooth]=victim_hvsm_nosmooth [noaug]=victim_hvsm_noaug)
  lane () { # trains and predicts a list of variant:arch
    local x v ar vd
    for x in "$@"; do v=${x%%:*}; ar=${x#*:}; vd=$A/B2/victim_${v}_$ar
      if [ "$v" = full ]; then vd=$R/victim_hvsm_$ar
      elif [ "$ar" = convnext_base ] && [ -n "${OLD[$v]:-}" ]; then vd=$R/${OLD[$v]}
      else victim "B2_train_${v}_$ar" "${PR[$v]}" "$ar" "$vd" || continue; fi
      pred "B2_pred_${v}_$ar" "$vd" "$ar" "$A/B2/preds/${v}_$ar"
    done
  }
  L1=(); L2=(); i=0
  for v in full nomom_a32 nosmooth noaug nomom_a2 full_a32; do for ar in $ARCHS; do
    [ $((i % 2)) -eq 0 ] && L1+=("$v:$ar") || L2+=("$v:$ar"); i=$((i + 1)); done; done
  lane "${L1[@]}" & lane "${L2[@]}" & wait
  job B2_report "tests" "$PY" "$AUD/b_report.py" "$A/B2/preds" "$A/B2_report.json"
  job B_report "report" "$PY" "$AUD/report.py" "$A" B
  echo "== stage B finished $(ts)"; touch "$A/STAGE_B_FINISHED"
fi
