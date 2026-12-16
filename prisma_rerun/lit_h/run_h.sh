#!/usr/bin/env bash
# H: LowKey diagnostics. New outputs only, in ~/PRISMA/runs/lit_checks/H. Resumable (finished jobs skipped; lowkey_protect.py skips finished images).
set -uo pipefail
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
HC=$(cd "$(dirname "$0")" && pwd); CODE=$(dirname "$HC")
R=$HOME/PRISMA/runs; D=$HOME/PRISMA/PRISMA_data; PY=$HOME/miniconda3/bin/python; LK=${LK:-$HOME/PRISMA/lowkey_src}
GPU=${GPU:-0}; export CUDA_VISIBLE_DEVICES=$GPU
H=$R/lit_checks/H; ST=$H/state; LOG=$H/logs; mkdir -p "$ST" "$LOG"
ts () { date '+%Y-%m-%d %H:%M:%S'; }
for p in "$CODE/lowkey_protect.py" "$LK/supp material/util/attack_utils.py" "$LK/models/evolve_ir50/backbone_ir50_ms1m_epoch120.pth" \
         "$LK/models/buffalo_l/w600k_r50.onnx" "$LK/models/antelopev2/antelopev2/glintr100.onnx" "$R/prot_lowkey/train" "$R/prot_hvsm/train" "$R/prot_fawkes_mid/train"; do
  [ -e "$p" ] || { echo "!! missing $p"; exit 1; }; done
"$PY" -c "import lpips, onnx, onnx2torch, cv2; print('== python ok:', __import__('sys').version.split()[0])" || exit 1
job () { local n=$1 tot=$2; shift 2
  [ -f "$ST/$n.done" ] && { echo "[skip] $n"; return 0; }
  printf '{"job":"%s","status":"running","start":"%s","total":"%s","log":"%s"}\n' "$n" "$(ts)" "$tot" "$LOG/$n.log" > "$ST/$n.json"
  echo ">> $(ts) START $n"
  ( cd "$CODE" && stdbuf -oL -eL "$@" ) > "$LOG/$n.log" 2>&1; local rc=$?
  if [ $rc -eq 0 ]; then touch "$ST/$n.done"; sed -i 's/"running"/"done"/' "$ST/$n.json"; echo ">> $(ts) DONE  $n"
  else sed -i 's/"running"/"failed"/' "$ST/$n.json"; echo "!! $(ts) FAILED $n (exit $rc): $(tail -3 "$LOG/$n.log" | tr '\n' ' ')"; fi
  return $rc; }
HL="$PY -W ignore $HC/h_lowkey.py"; COM=(--supp "$LK/supp material" --models "$LK/models" --data "$D" --runs "$R" --out "$H" --device cuda:0)
SETS=(lowkey="$R/prot_lowkey/train" prisma="$R/prot_hvsm/train" fawkes_mid="$R/prot_fawkes_mid/train")
echo "== H $(ts) on physical GPU $GPU"
job H_list "1" $HL list "${COM[@]}"
job H_cos200 "200 images" $HL cos "${COM[@]}" --list "$H/list200.txt" "${SETS[@]}"
job H_prep "80 images" $HL prep "${COM[@]}" --list "$H/pairs40.txt"
job H_loss5 "5 images" $HL loss "${COM[@]}" --list "$H/list200.txt"
job H_lowkey_csim0 "20 images" "$PY" -W ignore lowkey_protect.py --src "$H/sub20" --dst "$H/lowkey_csim0" --supp "$LK/supp material" --models "$LK/models" --c_sim 0
job H_cos20 "20 images" $HL cos "${COM[@]}" --list "$H/list20.txt" lowkey_csim0="$H/lowkey_csim0" "${SETS[@]}"
rm -f "$ST/H_summary.done"; job H_summary "1" $HL summary --out "$H"
echo "== H finished $(ts)"; touch "$H/STAGE_H_FINISHED"
