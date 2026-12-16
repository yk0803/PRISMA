#!/usr/bin/env bash
# Finishes phases B and C on both GPUs: eps=4 and no-momentum (sharded protection, val, quality, victims),
# NTIC=5 and eps=12 victims, NTIC=1 if not done/running. Resumable via .done markers and skipped images.
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
R=$HOME/PRISMA/runs; D=$HOME/PRISMA/PRISMA_data; M=$HOME/PRISMA/minors.txt
LOG=$R/logs/final; mkdir -p "$LOG"
SUR=$R/surrogate/model.pt
PA="--mode corrected --stop psnrhvsm --hvsm-thr 37.5"
NS=${NS:-2}
E4=0.01568627451
grep -q -- "--shard" protect.py || { echo "!! protect.py not patched"; exit 1; }
nimg () { find "$1" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l; }
unit () {
  local m=$1 g=$2; shift 2
  local n; n=$(basename "$(dirname "$m")")_$(basename "$m")
  [ -f "$m/.done" ] && { echo "[skip] $n"; return 0; }
  mkdir -p "$m"; echo ">> $(date +%H:%M) gpu$g START $n"
  stdbuf -oL -eL "$@" --device cuda:$g 2>&1 | stdbuf -oL tee "$LOG/$n.log" | sed -u "s/^/[$n g$g] /"
  if [ "${PIPESTATUS[0]}" -eq 0 ]; then touch "$m/.done"; echo ">> $(date +%H:%M) DONE $n"
  else echo "!! FAILED $n (see $LOG/$n.log)"; return 1; fi
}
sprot () {
  local dst=$1 src=$2 tg=$3; shift 3
  local n; n=$(basename "$(dirname "$dst")")_$(basename "$dst")
  [ -f "$dst/.done" ] && { echo "[skip] $n"; return 0; }
  mkdir -p "$dst"
  local tot=$((2 * NS)) i g pids=()
  echo ">> $(date +%H:%M) START $n in $tot shards"
  for ((i = 0; i < tot; i++)); do
    g=$((i % 2))
    ( stdbuf -oL -eL python protect.py --model "$SUR" --targets "$tg" --src "$src" --dst "$dst" $PA "$@" \
          --shard $i/$tot --device cuda:$g 2>&1 | stdbuf -oL tee "$LOG/${n}_s$i.log" | sed -u "s/^/[$n s$i g$g] /"
      exit "${PIPESTATUS[0]}" ) &
    pids+=($!)
  done
  local fail=0 p; for p in "${pids[@]}"; do wait "$p" || fail=1; done
  local a b; a=$(nimg "$src"); b=$(find "$dst" -name '*.png' | wc -l)
  if [ $fail -eq 0 ] && [ "$a" -eq "$b" ]; then touch "$dst/.done"; echo ">> $(date +%H:%M) DONE $n ($b/$a images)"
  else echo "!! FAILED $n (fail=$fail, $b/$a images; see $LOG/${n}_s*.log)"; return 1; fi
}
victim () {
  unit "$2" "$3" python train_fr.py --arch convnext_base --train "$1/train" --val "$1/val" --out "$2" \
       --probe clean_test=$D/test --probe "prot_train=$1/train" --subset "$M" --workers 4
}
job_e4 () {
  local pr=$R/prot_hvsm_e4
  sprot $pr/train $D/train $R/targets_ntic2.pth --eps $E4 &&
  sprot $pr/val   $D/val   $R/targets_ntic2.pth --eps $E4 &&
  victim $pr $R/victim_hvsm_e4 0
}
job_nomom () {
  local pr=$R/prot_hvsm_nomom
  sprot $pr/train $D/train $R/targets_ntic2.pth --no-momentum &&
  sprot $pr/val   $D/val   $R/targets_ntic2.pth --no-momentum &&
  { unit $pr/metrics 1 python metrics.py --clean $D/train --prot $pr/train --out $pr/metrics_train.json --workers 8
    victim $pr $R/victim_hvsm_nomom 1; }
}
job_rest () {
  local pr=$R/prot_hvsm_ntic5
  sprot $pr/train $D/train $R/targets_ntic5.pth && sprot $pr/val $D/val $R/targets_ntic5.pth &&
    victim $pr $R/victim_hvsm_ntic5 1
  if [ -f $R/prot_hvsm_e12/val/.done ]; then victim $R/prot_hvsm_e12 $R/victim_hvsm_e12 1
  else echo "!! prot_hvsm_e12/val not done: e12 victim skipped"; fi
  if [ -f $R/victim_hvsm_ntic1/.done ] || tmux has -t hv_ntic1 2>/dev/null; then echo "[skip] ntic1 (done or running in hv_ntic1)"
  else pr=$R/prot_hvsm_ntic1
    sprot $pr/train $D/train $R/targets_ntic1.pth && sprot $pr/val $D/val $R/targets_ntic1.pth &&
      victim $pr $R/victim_hvsm_ntic1 0
  fi
}
echo "== run_final.sh $(date)  NS=$NS shards per GPU per job"
job_e4 & job_rest & wait
{
  echo "*****  PRINT FOR ME  *****  $(date)"
  for d in prot_hvsm_e4/train prot_hvsm_e4/val victim_hvsm_e4 prot_hvsm_nomom/train prot_hvsm_nomom/val prot_hvsm_nomom/metrics \
           victim_hvsm_nomom victim_hvsm_ntic5 victim_hvsm_e12 victim_hvsm_ntic1; do
    [ -f $R/$d/.done ] && echo "done     $d" || echo "NOT DONE $d"; done
  python - <<'PY'
import json, os, glob
R = os.path.expanduser('~/PRISMA/runs')
for v in ('e4', 'e12', 'ntic1', 'ntic5', 'nomom'):
    f = f'{R}/victim_hvsm_{v}/results.json'
    if os.path.isfile(f):
        d = json.load(open(f)); d = d[-1] if isinstance(d, list) else d
        print(f'victim {v:6s}', ' '.join(f'{k}={d[k]:.2f}' for k in ('clean_test_acc', 'clean_test_acc_subset', 'prot_train_acc') if k in d))
f = f'{R}/prot_hvsm_nomom/metrics_train.json'
if os.path.isfile(f):
    s = json.load(open(f))['summary']
    print('nomom quality', ' '.join(f'{k}={s[k]["mean"]:.3f}' for k in ('psnr_hvsm', 'ssim', 'lpips', 'mse', 'linf') if k in s))
for v in ('e4', 'nomom', 'ntic5'):
    for t in sorted(glob.glob(f'{R}/prot_hvsm_{v}/train/_protect_summary*.txt')):
        print(v, os.path.basename(t), open(t).read().split('\n')[1])
PY
  echo "*****"
} 2>&1 | tee "$LOG/SUMMARY.txt"
echo "== run_final.sh finished $(date)"
