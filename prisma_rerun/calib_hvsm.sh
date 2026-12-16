#!/usr/bin/env bash
# Choose PRISMA's PSNR-HVS-M floor T on the 100-image calibration set, by the rule fixed on 29 Oct:
#   T = the lowest value at which PRISMA is at least as clean as BOTH LowKey (official, c_sim 0.05) and
#       Fawkes (official, mid) on all four metrics: PSNR-HVS-M >=, SSIM >=, LPIPS <=, MSE <= (means).
# Uses quality only; no privacy numbers are looked at. Same surrogate and targets as the main runs.
# Needs protect.py patched with patch_protect_hvsm.py. Resumable; safe to kill.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
RUNS=$HOME/PRISMA/runs; C=$RUNS/calib; LOG=$RUNS/logs; GPU=${GPU:-0}
TS=${TS:-"35.8 36.5 37.0 37.5 38.0 38.5"}
mkdir -p "$LOG"
ts () { date +%T; }
grep -q -- "--stop" protect.py || { echo "!! protect.py not patched: run python patch_protect_hvsm.py first"; exit 1; }
[ -d "$C/clean" ] || { echo "!! $C/clean not found"; exit 1; }

for T in $TS; do
  D=$C/prisma_hvsm_n2_$T
  if [ ! -f "$D/.done" ]; then
    echo "[$(ts)] protect calib set, PSNR-HVS-M >= $T dB"
    python -W ignore protect.py --model "$RUNS/surrogate/model.pt" --targets "$RUNS/targets_ntic2.pth" \
        --src "$C/clean" --dst "$D" --mode corrected --stop psnrhvsm --hvsm-thr $T --device cuda:$GPU 2>&1 \
      | tee "$LOG/calib_hvsm_$T.log" | grep --line-buffered -E 'batch|Error|Traceback'
    [ "${PIPESTATUS[0]}" -eq 0 ] && touch "$D/.done" || { echo "!! protect T=$T failed (see $LOG/calib_hvsm_$T.log)"; exit 1; }
  else echo "[skip] protect T=$T"; fi
  if [ ! -f "$D/metrics.json" ]; then
    echo "[$(ts)] metrics T=$T"
    python -W ignore metrics.py --clean "$C/clean" --prot "$D" --out "$D/metrics.json" --device cuda:$GPU --workers 8 \
      > "$LOG/calib_hvsm_${T}_metrics.log" 2>&1 || { echo "!! metrics T=$T failed (see $LOG/calib_hvsm_${T}_metrics.log)"; exit 1; }
  fi
done

python - "$C" $TS <<'PY' | tee "$C/hvsm_calibration_SUMMARY.txt"
import json, sys
C, Ts = sys.argv[1], sys.argv[2:]
def S(p):
    d = json.load(open(p)); s = d['summary']
    return {k: s[k]['mean'] for k in ('psnr_hvsm', 'ssim', 'lpips', 'mse')}, d['per_image']
lk, _ = S(f'{C}/lowkey_c0.05_i50/metrics.json')
fw, _ = S(f'{C}/fawkes_mid/metrics.json')
print('*****  PRINT FOR ME  *****')
print('calibration set (100 images), means; rule: PRISMA at least as clean as LowKey AND Fawkes mid on all four')
print(f'{"setting":24}{"PSNR-HVS-M":>11}{"SSIM":>8}{"LPIPS":>8}{"MSE":>8}{"min HVS-M":>11}{"all>=T":>8}{"rule":>6}')
for name, m in [('LowKey (official)', lk), ('Fawkes mid', fw)]:
    print(f'{name:24}{m["psnr_hvsm"]:>11.2f}{m["ssim"]:>8.3f}{m["lpips"]:>8.3f}{m["mse"]:>8.2f}')
try:
    cur, cpi = S(f'{C}/prisma/metrics.json')
    print(f'{"PRISMA current (luma)":24}{cur["psnr_hvsm"]:>11.2f}{cur["ssim"]:>8.3f}{cur["lpips"]:>8.3f}{cur["mse"]:>8.2f}'
          f'{min(r["psnr_hvsm"] for r in cpi.values()):>11.2f}')
except Exception:
    pass
chosen = None
for T in Ts:
    try:
        m, pi = S(f'{C}/prisma_hvsm_n2_{T}/metrics.json')
    except Exception:
        print(f'T={T}: missing'); continue
    mn = min(r['psnr_hvsm'] for r in pi.values())
    floor_ok = mn >= float(T) - 1e-9
    rule = (m['psnr_hvsm'] >= max(lk['psnr_hvsm'], fw['psnr_hvsm']) and m['ssim'] >= max(lk['ssim'], fw['ssim'])
            and m['lpips'] <= min(lk['lpips'], fw['lpips']) and m['mse'] <= min(lk['mse'], fw['mse']))
    if rule and floor_ok and chosen is None:
        chosen = T
    print(f'{"PRISMA T=" + T:24}{m["psnr_hvsm"]:>11.2f}{m["ssim"]:>8.3f}{m["lpips"]:>8.3f}{m["mse"]:>8.2f}'
          f'{mn:>11.2f}{("yes" if floor_ok else "NO"):>8}{("yes" if rule else "no"):>6}')
print('CHOSEN T =', chosen if chosen else 'none of the tested values satisfies the rule (extend TS upward)')
print('*****')
PY
echo "[$(ts)] done; summary in $C/hvsm_calibration_SUMMARY.txt"
