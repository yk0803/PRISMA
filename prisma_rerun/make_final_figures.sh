#!/usr/bin/env bash
# The two final figures (same 8 faces, same order):
#   fig_comparison_images.pdf   Original | PRISMA | LowKey | Fawkes
#   fig_comparison_heatmap.pdf  PRISMA | LowKey | Fawkes: pixel change (RMS over 4x4 blocks, 8-bit levels) drawn on the
#                               original only where it is >= 2 levels (green -> yellow -> red up to 12); every other pixel is copied from the original.
set -euo pipefail
cd "$(dirname "$0")"
grep -q "choices=\['pixel', 'ssim', 'lpips'\]" make_visuals.py || { echo "!! make_visuals.py here is an OLD copy: copy the new one again"; exit 1; }
P=~/miniconda3/bin/python; F=~/PRISMA/runs/figures
mkdir -p "$F"
rm -f "$F"/fig_comparison_heatmap_*.pdf "$F"/fig_comparison_heatmap_*.png
FACES=("Denzel Washington/8" "Miranda Cosgrove/96" "Kit Harington/6" "Chloe Grace Moretz/262" "Jaden Smith/37" "Ava Marie Foley/177" "Camilla Sletten/91" "Irrfan Khan/1")
$P make_visuals.py --files "${FACES[@]}" --crop 1.0 --no-diff --out "$F/fig_comparison_images.pdf"
$P make_visuals.py --files "${FACES[@]}" --crop 1.0 --heatmap --no-orig --map pixel --vmax 12 --min 2 --out "$F/fig_comparison_heatmap.pdf"
ls -la "$F"/fig_comparison_images.pdf "$F"/fig_comparison_heatmap.pdf
