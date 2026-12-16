#!/usr/bin/env bash
# Figure 1 (strongest settings): Original | LowKey (c_sim 0.005) | Fawkes (high), 4 faces from the calibration set,
# plus the quality numbers of both settings for the Related Work text.
set -euo pipefail
cd "$(dirname "$0")"
P=~/miniconda3/bin/python; C=~/PRISMA/runs/calib; F=~/PRISMA/runs/figures
mkdir -p "$F"
$P make_visuals.py --src $C/clean --top 4 --crop 1.0 --no-diff \
  --row "LowKey=$C/lowkey_c0.005_i50" --row "Fawkes=$C/fawkes_high" --out "$F/strongest_settings.pdf"
[ -f $C/lowkey_c0.005_i50/metrics.json ] || $P -W ignore metrics.py --clean $C/clean --prot $C/lowkey_c0.005_i50 \
  --out $C/lowkey_c0.005_i50/metrics.json --device cuda:0 --workers 8 > /dev/null
for m in lowkey_c0.005_i50 fawkes_high; do
  $P -c "import json;s=json.load(open('$C/$m/metrics.json'))['summary'];print('$m:', {k:round(s[k]['mean'],3) for k in ('psnr_hvsm','ssim','lpips','mse')})"
done
ls -la "$F/strongest_settings.pdf"
