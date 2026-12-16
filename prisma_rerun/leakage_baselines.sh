#!/usr/bin/env bash
# Baseline columns of the leakage table (submitted Table 4), on the revision protocol.
# For m in {lowkey, fawkes_mid} and leaked fraction f in {0,5,15,20,50,80}%: minors-only scenario in which a
# fraction f of each minor's protected training images is replaced by its clean original
# (build_scenario.py --mode fraction, same seed as the PRISMA runs), then one ConvNeXt victim (CNN recipe).
# 0% is the minors-only scenario itself, so it reuses victim_${m}_minors_convnext_base when present.
# Waits while minors_baselines.sh is running (shared GPU). Fawkes waits for the Fawkes-mid run, as there.
# Resumable; safe to kill.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
DATA=$HOME/PRISMA/PRISMA_data; RUNS=$HOME/PRISMA/runs; MINORS=$HOME/PRISMA/minors.txt; LOG=$RUNS/logs
SC=$RUNS/scenario; GPU=${GPU:-1}; WORKERS_DL=${WORKERS_DL:-4}; PCTS="0 5 15 20 50 80"
mkdir -p "$SC" "$LOG"
ts () { date +%T; }


ready () {
  case $1 in
    lowkey) [ -d "$RUNS/prot_lowkey/train" ] ;;
    fawkes_mid) [ -f "$RUNS/prot_fawkes_mid/train/.assembled" ] && ! pgrep -u "$USER" -f "envs/fawkes/bin/fawkes" > /dev/null ;;
  esac
}

for m in lowkey fawkes_mid; do
  PR=$RUNS/prot_$m
  if ! ready $m; then echo "[$(ts)] [wait] $m not ready; rerun this script after the Fawkes-mid run ends"; continue; fi
  echo "[$(ts)] ===== $m ====="
  for pct in $PCTS; do
    o=$RUNS/victim_${m}_f${pct}_convnext_base
    [ -f "$o/.done" ] && { echo "[skip] $m f$pct"; continue; }
    if [ "$pct" = 0 ] && [ -f "$RUNS/victim_${m}_minors_convnext_base/.done" ]; then
      ln -sfn "$RUNS/victim_${m}_minors_convnext_base" "$o"; echo "[reuse] $m f0 = minors-only ConvNeXt"; continue; fi
    S=$SC/f${pct}_$m
    [ -f "$S/.built" ] || { python build_scenario.py --mode fraction --frac "$(python -c "print($pct/100)")" --clean "$DATA" \
        --prot "$PR" --minors "$MINORS" --out "$S" && touch "$S/.built" || { echo "!! scenario $m f$pct failed"; exit 1; }; }
    echo "[$(ts)] victim $m f$pct convnext_base (cuda:$GPU)"
    stdbuf -oL -eL python -W ignore train_fr.py --arch convnext_base --train "$S/train" --val "$S/val" --out "$o" \
        --probe clean_test="$DATA/test" --subset "$MINORS" --workers $WORKERS_DL --device cuda:$GPU 2>&1 \
      | stdbuf -oL tee "$LOG/victim_${m}_f${pct}.log" | stdbuf -oL grep --line-buffered -E 'epoch|Error|Traceback' | stdbuf -oL sed "s/^/  [f$pct] /"
    [ "${PIPESTATUS[0]}" -eq 0 ] && touch "$o/.done" || { echo "!! victim $m f$pct failed (see $LOG/victim_${m}_f${pct}.log)"; exit 1; }
  done
done

python - "$RUNS" <<'PY' | tee "$RUNS/leakage_baselines_SUMMARY.txt"
import glob, json, sys
R = sys.argv[1]
def subset(path):
    try: return float(json.load(open(path))['clean_test_acc_subset'])
    except Exception: return None
def prisma(pct):  # PRISMA leakage victims from run_all.sh phase_D (name not fixed here: search)
    if pct == 0:
        v = subset(f'{R}/victim_corrected_minors_convnext_base/results.json')
        if v is not None: return v
    for p in sorted(glob.glob(f'{R}/victim_corrected*f{pct}*convnext*/results.json')):
        v = subset(p)
        if v is not None: return v
    return None
f1 = lambda v: '-' if v is None else f'{v:.1f}'
print('*****  PRINT FOR ME  *****')
print('leakage: clean-probe recognition of the 53 minors (%), ConvNeXt')
print(f'{"leaked":>7}{"PRISMA":>9}{"LowKey":>9}{"Fawkes mid":>12}')
for pct in [0, 5, 15, 20, 50, 80]:
    lk = subset(f'{R}/victim_lowkey_f{pct}_convnext_base/results.json')
    fw = subset(f'{R}/victim_fawkes_mid_f{pct}_convnext_base/results.json')
    print(f'{pct:>6}%{f1(prisma(pct)):>9}{f1(lk):>9}{f1(fw):>12}')
print('PRISMA dirs found:', sorted(glob.glob(f'{R}/victim_corrected*f*convnext*')))
print('*****')
PY
echo "[$(ts)] done; summary in $RUNS/leakage_baselines_SUMMARY.txt"
