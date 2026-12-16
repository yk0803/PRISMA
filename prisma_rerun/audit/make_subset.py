"""Fixed subset of training images spread over all classes, as a symlink tree (for the grid runs).
Usage: make_subset.py TRAIN_DIR OUT_DIR N"""
import os, sys
src, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
allf = sorted((c, f) for c in sorted(os.listdir(src)) if os.path.isdir(os.path.join(src, c))
              for f in sorted(os.listdir(os.path.join(src, c))) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
pick = allf[::max(1, len(allf) // n)][:n]
for c, f in pick:
    os.makedirs(os.path.join(out, 'src', c), exist_ok=True)
    d = os.path.join(out, 'src', c, f)
    if not os.path.lexists(d): os.symlink(os.path.join(src, c, f), d)
open(os.path.join(out, 'subset.txt'), 'w').write(''.join(f'{c}/{f}\n' for c, f in pick))
print(f'subset: {len(pick)} images from {len({c for c, _ in pick})} classes -> {out}/src')
