# Max absolute difference (8-bit levels) between two folders of PNGs with the same relative paths.
import sys, os, glob, numpy as np
from PIL import Image
a, b, lim = sys.argv[1], sys.argv[2], int(sys.argv[3])
fa = sorted(os.path.relpath(p, a) for p in glob.glob(f'{a}/*/*.png'))
fb = set(os.path.relpath(p, b) for p in glob.glob(f'{b}/*/*.png'))
if not fa or set(fa) != fb: sys.exit(f'!! file sets differ: {len(fa)} vs {len(fb)}')
mx, mean = 0, []
for r in fa:
    x = np.asarray(Image.open(f'{a}/{r}'), np.int16); y = np.asarray(Image.open(f'{b}/{r}'), np.int16)
    d = np.abs(x - y); mx = max(mx, int(d.max())); mean.append(float(d.mean()))
print(f'{len(fa)} images  max |diff| {mx} levels  mean |diff| {np.mean(mean):.4f}')
sys.exit(0 if mx <= lim else 1)
