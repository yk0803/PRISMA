"""A4: pixel comparison of re-protected images with the main run (same relative paths)."""
import json, os, sys
import numpy as np
from PIL import Image
new, old, out = sys.argv[1:4]
rows = []
for c in sorted(os.listdir(new)):
    if not os.path.isdir(os.path.join(new, c)): continue
    for f in sorted(os.listdir(os.path.join(new, c))):
        if not f.endswith('.png'): continue
        o = os.path.join(old, c, f)
        if not os.path.isfile(o): rows.append(dict(file=f'{c}/{f}', missing_in_main=True)); continue
        a = np.asarray(Image.open(os.path.join(new, c, f)).convert('RGB')).astype(np.int16)
        b = np.asarray(Image.open(o).convert('RGB')).astype(np.int16)
        d = np.abs(a - b) if a.shape == b.shape else None
        rows.append(dict(file=f'{c}/{f}', identical=bool(d is not None and not d.any()),
                         max_abs=None if d is None else int(d.max()), mean_abs=None if d is None else float(d.mean()),
                         differing_pixels=None if d is None else float((d.max(axis=2) > 0).mean())))
s = dict(n=len(rows), identical=sum(r.get('identical', False) for r in rows),
         max_abs=max([r['max_abs'] for r in rows if r.get('max_abs') is not None] or [None]), rows=rows)
json.dump(s, open(out, 'w'), indent=1)
print(f"compared {s['n']}: identical {s['identical']}, max abs diff {s['max_abs']} (8-bit levels)")
