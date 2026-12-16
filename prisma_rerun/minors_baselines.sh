#!/usr/bin/env bash
# Baseline rows for the minors-only table and the baseline reverse-attack table (submitted Tables 3 and 5),
# rebuilt on the revision protocol. For each method m in {lowkey, fawkes_mid}:
#   1. minors-only scenario: adults clean, minors protected by m   (build_scenario.py, symlinks)
#   2. 5 victims trained on it, same CNN recipe as phase_D          -> runs/victim_${m}_minors_<arch>
#   3. reverse attack as in the submitted paper: the minors' probe images are protected with the same method m,
#      adults' probes stay clean                                    -> runs/reverse_${m}_minors/test
#   4. every victim re-scored on those probes (minors subset)       -> runs/reverse_${m}_minors_<arch>/eval.json
# LowKey runs now. Fawkes waits until the Fawkes-mid run has assembled its train set and its workers have exited
# (RAM); rerun the same command later and it continues. Resumable; safe to kill.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
DATA=$HOME/PRISMA/PRISMA_data; RUNS=$HOME/PRISMA/runs; MINORS=$HOME/PRISMA/minors.txt; LOG=$RUNS/logs
SC=$RUNS/scenario; GPU=${GPU:-1}; WORKERS_DL=${WORKERS_DL:-4}
LK_SUPP=${LK_SUPP:-"$HOME/PRISMA/lowkey_src/supp material"}; LK_MODELS=${LK_MODELS:-$HOME/PRISMA/lowkey_src/models}
FAWKES_BIN=${FAWKES_BIN:-$HOME/miniconda3/envs/fawkes/bin/fawkes}
ARCHS="convnext_base resnet101 vgg16 efficientnet_b0 mobilenet_v3_large"
mkdir -p "$SC" "$LOG"
ts () { date +%T; }

ready () {  # is method $1 ready to run?
  case $1 in
    lowkey) [ -d "$RUNS/prot_lowkey/train" ] ;;
    fawkes_mid) [ -f "$RUNS/prot_fawkes_mid/train/.assembled" ] && ! pgrep -u "$USER" -f "envs/fawkes/bin/fawkes" > /dev/null ;;
  esac
}

protect_minor_probes () {  # $1 method, $2 work dir -> fills $2/prot/<cls>/<stem>.png for the minors' probes
  local m=$1 W=$2
  case $m in
    lowkey)
      [ -d "$LK_SUPP" ] && [ -d "$LK_MODELS" ] || { echo "!! LowKey paths not found: '$LK_SUPP' / '$LK_MODELS'"
        echo "   set LK_SUPP=... LK_MODELS=... as used in lowkey_full.sh (grep -n lowkey_protect lowkey_full.sh)"; return 1; }
      mkdir -p "$W/src"
      while IFS= read -r c; do [ -n "$c" ] && [ -d "$DATA/test/$c" ] && { mkdir -p "$W/src/$c"
        for f in "$DATA/test/$c"/*; do ln -sfn "$f" "$W/src/$c/$(basename "$f")"; done; }; done < "$MINORS"
      CUDA_VISIBLE_DEVICES=$GPU python -W ignore lowkey_protect.py --src "$W/src" --dst "$W/prot" \
          --supp "$LK_SUPP" --models "$LK_MODELS" --threads 4 > "$LOG/reverse_lowkey_minors_protect.log" 2>&1 ;;
    fawkes_mid)
      mkdir -p "$W/flat"
      while IFS= read -r c; do [ -n "$c" ] && [ -d "$DATA/test/$c" ] && for f in "$DATA/test/$c"/*; do
          b=$(basename "$f"); cp -n "$f" "$W/flat/${c}__${b}"; done; done < "$MINORS"
      CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2 TF_CPP_MIN_LOG_LEVEL=3 \
        "$FAWKES_BIN" -d "$W/flat" -m mid --batch-size 16 > "$LOG/reverse_fawkes_mid_minors_protect.log" 2>&1 || return 1
      python - "$W/flat" "$W/prot" <<'PY'
import os, re, shutil, sys
flat, dst = sys.argv[1:3]
for f in os.listdir(flat):
    m = re.match(r'(.+?)__(.+?)(_(?:low|mid|high))?_cloaked\.png$', f)
    if m:
        os.makedirs(os.path.join(dst, m.group(1)), exist_ok=True)
        shutil.copy(os.path.join(flat, f), os.path.join(dst, m.group(1), m.group(2) + '.png'))
PY
      ;;
  esac
}

assemble_probe_tree () {  # $1 work dir: test/<cls>/ = protected minors (clean if no face), adults clean
  python - "$DATA/test" "$1/prot" "$1/test" "$MINORS" <<'PY'
import os, sys
clean, prot, out, mfile = sys.argv[1:5]
minors = {l.strip() for l in open(mfile) if l.strip()}
n_prot = n_noface = 0; noface = []
for c in sorted(os.listdir(clean)):
    if not os.path.isdir(os.path.join(clean, c)): continue
    os.makedirs(os.path.join(out, c), exist_ok=True)
    pstems = {}
    if c in minors and os.path.isdir(os.path.join(prot, c)):
        pstems = {os.path.splitext(f)[0]: f for f in os.listdir(os.path.join(prot, c))}
    for f in sorted(os.listdir(os.path.join(clean, c))):
        st = os.path.splitext(f)[0]
        if c in minors and st in pstems:
            src, name = os.path.join(prot, c, pstems[st]), pstems[st]; n_prot += 1
        else:
            src, name = os.path.join(clean, c, f), f
            if c in minors: n_noface += 1; noface.append(f'{c}/{f}')
        d = os.path.join(out, c, name)
        if not os.path.lexists(d): os.symlink(os.path.abspath(src), d)
open(os.path.join(out, '_unprotected_minor_probes.txt'), 'w').write('\n'.join(noface))
print(f'probe tree: {n_prot} minor probes protected, {n_noface} left clean (no face / failed)')
PY
}

for m in lowkey fawkes_mid; do
  PR=$RUNS/prot_$m; S=$SC/minors_$m; W=$RUNS/reverse_${m}_minors
  if ! ready $m; then echo "[$(ts)] [wait] $m not ready (Fawkes-mid run still going); rerun this script after it ends"; continue; fi
  echo "[$(ts)] ===== $m ====="
  [ -f "$S/.built" ] || { python build_scenario.py --mode minors --clean "$DATA" --prot "$PR" --minors "$MINORS" --out "$S" \
      && touch "$S/.built" || { echo "!! scenario $m failed"; exit 1; }; }
  for a in $ARCHS; do
    o=$RUNS/victim_${m}_minors_$a; [ -f "$o/.done" ] && { echo "[skip] victim $m $a"; continue; }
    echo "[$(ts)] victim $m minors $a (cuda:$GPU)"
    stdbuf -oL -eL python -W ignore train_fr.py --arch $a --train "$S/train" --val "$S/val" --out "$o" \
        --probe clean_test="$DATA/test" --probe prot_train="$S/train" --subset "$MINORS" --workers $WORKERS_DL --device cuda:$GPU 2>&1 \
      | stdbuf -oL tee "$LOG/victim_${m}_minors_$a.log" | stdbuf -oL grep --line-buffered -E 'epoch|Error|Traceback' | stdbuf -oL sed "s/^/  [$a] /"
    [ "${PIPESTATUS[0]}" -eq 0 ] && touch "$o/.done" || { echo "!! victim $m $a failed (see $LOG/victim_${m}_minors_$a.log)"; exit 1; }
  done
  if [ ! -f "$W/test/.done" ]; then
    echo "[$(ts)] protecting the minors' probes with $m"
    protect_minor_probes $m "$W" || { echo "!! probe protection $m failed (see $LOG/reverse_${m}_minors_protect.log)"; exit 1; }
    assemble_probe_tree "$W" && touch "$W/test/.done" || { echo "!! probe tree $m failed"; exit 1; }
  fi
  for a in $ARCHS; do
    v=$RUNS/victim_${m}_minors_$a; o=$RUNS/reverse_${m}_minors_$a/eval.json; mkdir -p "$(dirname "$o")"
    [ -f "$o" ] && { echo "[skip] reverse eval $m $a"; continue; }
    python -W ignore eval.py --model "$v/model.pt" --ref "$S/train" --arch $a --probe reverse="$W/test" \
        --subset "$MINORS" --out "$o" --device cuda:$GPU > "$LOG/reverse_${m}_minors_$a.log" 2>&1 \
      && echo "  [$(ts)] reverse eval $m $a done" || { echo "!! reverse eval $m $a failed (see $LOG/reverse_${m}_minors_$a.log)"; exit 1; }
  done
done

python - "$RUNS" <<'PY' | tee "$RUNS/minors_baselines_SUMMARY.txt"
import json, os, sys
R = sys.argv[1]
try:
    from scipy.stats import fisher_exact
except Exception:
    fisher_exact = None
def J(f):
    try: return json.load(open(f))
    except Exception: return {}
f1 = lambda v: '-' if v is None else f'{float(v):.1f}'
print('*****  PRINT FOR ME  *****')
print('minors-only scenario, accuracy on the 53 minors (%)')
print(f'{"method":12}{"victim":20}{"prot-train":>11}{"clean":>8}{"reverse":>9}{"p(rev>clean)":>14}')
for m in ['corrected', 'lowkey', 'fawkes_mid']:
    for a in ['convnext_base', 'resnet101', 'vgg16', 'efficientnet_b0', 'mobilenet_v3_large']:
        v = J(f'{R}/victim_{m}_minors_{a}/results.json'); e = J(f'{R}/reverse_{m}_minors_{a}/eval.json')
        if not v: continue
        pt = v.get('prot_train_acc_subset'); c = v.get('clean_test_acc_subset'); r = e.get('reverse_acc_subset')
        n = v.get('clean_test_n_subset') or 53; p = ''
        if fisher_exact and c is not None and r is not None:
            kc, kr = round(c * n / 100), round(r * n / 100)
            p = f'{fisher_exact([[kr, n - kr], [kc, n - kc]], alternative="greater")[1]:.2g}'
        print(f'{m:12}{a:20}{f1(pt):>11}{f1(c):>8}{f1(r):>9}{p:>14}')
for m in ['lowkey', 'fawkes_mid']:
    f = f'{R}/reverse_{m}_minors/test/_unprotected_minor_probes.txt'
    if os.path.exists(f): print(m, 'minor probes left clean:', sum(1 for l in open(f) if l.strip()))
print('*****')
PY
echo "[$(ts)] done; summary in $RUNS/minors_baselines_SUMMARY.txt"
