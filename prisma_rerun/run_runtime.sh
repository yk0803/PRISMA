#!/usr/bin/env bash
# Runtime on equal ground: same N training images, same machine, one method at a time on GPU 0, nothing else running.
#   PRISMA: Stage 1 (surrogate training + target features, once for the whole training set, amortized per image) + Stage 2 on the N images.
#   Lowkey: official attack (lowkey_protect.py, as in all experiments); ensemble pre-trained.
#   Fawkes: `mid`, as in all experiments (CPU: TensorFlow 2.9 does not run on these GPUs); extractors pre-trained.
# Resumable: finished steps are recorded in times.txt and skipped on re-launch.
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
R=$HOME/PRISMA/runs; D=$HOME/PRISMA/PRISMA_data; RT=$R/runtime; LOG=$RT/logs; mkdir -p "$LOG"
N=${N:-200}
PA="--mode corrected --stop psnrhvsm --hvsm-thr 37.5"
LK_SUPP=${LK_SUPP:-"$HOME/PRISMA/lowkey_src/supp material"}; LK_MODELS=${LK_MODELS:-$HOME/PRISMA/lowkey_src/models}
FAWKES_BIN=${FAWKES_BIN:-$HOME/miniconda3/envs/fawkes/bin/fawkes}
T=$RT/times.txt; touch "$T"
for f in protect.py train_fr.py targets.py lowkey_protect.py; do [ -f "$f" ] || { echo "!! $f not found in $(pwd)"; exit 1; }; done
[ -d "$LK_SUPP" ] && [ -d "$LK_MODELS" ] || { echo "!! Lowkey paths not found: '$LK_SUPP' / '$LK_MODELS'"; exit 1; }
[ -x "$FAWKES_BIN" ] || { echo "!! Fawkes not found: $FAWKES_BIN"; exit 1; }
if pgrep -u "$USER" -f "protect.py|train_fr.py|anonbench" -r R,D > /dev/null; then
  echo "!! other jobs are running (would distort timings):"; pgrep -u "$USER" -af "protect.py|train_fr.py|anonbench" -r R,D | cut -c1-140; exit 1
fi
if [ ! -f "$RT/subset.txt" ]; then
  python - "$D/train" "$RT" "$N" <<'PY'
import os, sys, shutil
src, rt, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
allf = sorted(os.path.join(c, f) for c in os.listdir(src) if os.path.isdir(os.path.join(src, c))
              for f in os.listdir(os.path.join(src, c)))
pick = allf[::max(1, len(allf) // n)][:n]
for rel in pick:
    c, f = os.path.split(rel)
    os.makedirs(os.path.join(rt, 'src', c), exist_ok=True)
    os.symlink(os.path.join(src, rel), os.path.join(rt, 'src', c, f))
    os.makedirs(os.path.join(rt, 'flat'), exist_ok=True)
    shutil.copy(os.path.join(src, rel), os.path.join(rt, 'flat', f'{c}__{f}'))
open(os.path.join(rt, 'subset.txt'), 'w').write('\n'.join(pick) + '\n')
print(f'subset: {len(pick)} images from {len({os.path.dirname(p) for p in pick})} classes (of {len(allf)} training images)')
PY
fi
step () {
  local n=$1; shift
  grep -q "^$n " "$T" && { echo "[skip] $n ($(grep "^$n " "$T" | cut -d' ' -f2) s)"; return 0; }
  echo ">> $(date +%H:%M:%S) START $n"
  local t0 t1; t0=$(date +%s.%N)
  stdbuf -oL -eL "$@" 2>&1 | stdbuf -oL tee "$LOG/$n.log" | sed -u "s/^/[$n] /"
  local rc=${PIPESTATUS[0]}; t1=$(date +%s.%N)
  [ "$rc" -eq 0 ] || { echo "!! FAILED $n (exit $rc, see $LOG/$n.log)"; return 1; }
  local s; s=$(python -c "print(round($t1-$t0,1))"); echo "$n $s" >> "$T"; echo ">> $(date +%H:%M:%S) DONE $n: $s s"
}
echo "== runtime $(date)  N=$N"
step prisma_stage1_surrogate python train_fr.py --arch convnext_base --train "$D/train" --val "$D/val" --out "$RT/surrogate" \
     --workers 4 --device cuda:0 &&
step prisma_stage1_targets python targets.py --model "$RT/surrogate/model.pt" --train "$D/train" --ntic 2 --out "$RT/targets.pth" --device cuda:0 &&
step prisma_stage2 python protect.py --model "$R/surrogate/model.pt" --targets "$R/targets_ntic2.pth" --src "$RT/src" --dst "$RT/prisma" $PA --device cuda:0 &&
step lowkey env CUDA_VISIBLE_DEVICES=0 python -W ignore lowkey_protect.py --src "$RT/src" --dst "$RT/lowkey" \
     --supp "$LK_SUPP" --models "$LK_MODELS" --threads 4 &&
step fawkes_mid env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2 TF_CPP_MIN_LOG_LEVEL=3 \
     "$FAWKES_BIN" -d "$RT/flat" -m mid --batch-size 16
{
  echo "*****  PRINT FOR ME  *****  $(date)"
  echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1); CPU: $(lscpu | sed -n 's/^Model name: *//p')"
  python - "$T" "$N" "$(find "$D/train" -type f | wc -l)" <<'PY'
import sys
t = dict(l.split() for l in open(sys.argv[1]) if l.strip()); n = int(sys.argv[2]); ntrain = int(sys.argv[3])
g = lambda k: float(t[k]) if k in t else None
for k, v in t.items(): print(f'{k:26s} {float(v):9.1f} s')
s1 = (g('prisma_stage1_surrogate') or 0) + (g('prisma_stage1_targets') or 0)
if g('prisma_stage2') is not None:
    print(f'PRISMA per image: stage 2 {g("prisma_stage2")/n:.2f} s + stage 1 {s1/ntrain:.2f} s (over {ntrain} images) = {g("prisma_stage2")/n + s1/ntrain:.2f} s')
for k in ('lowkey', 'fawkes_mid'):
    if g(k) is not None: print(f'{k} per image: {g(k)/n:.2f} s')
PY
  echo "*****"
} 2>&1 | tee "$RT/SUMMARY.txt"
echo "== runtime finished $(date)"
