"""D: JPEG-compress a protected set (train and val) at a given quality; output <stem>.jpg in a new folder.
Resumable (existing outputs skipped, written atomically). Usage: jpeg_set.py SRC_ROOT DST_ROOT QUALITY"""
import os, sys, time
from PIL import Image
S, T, Q = sys.argv[1], sys.argv[2], int(sys.argv[3])
items = [(sp, c, f) for sp in ('train', 'val') for c in sorted(os.listdir(f'{S}/{sp}')) if os.path.isdir(f'{S}/{sp}/{c}')
         for f in sorted(os.listdir(f'{S}/{sp}/{c}')) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
t0 = last = time.time(); done = 0
for i, (sp, c, f) in enumerate(items, 1):
    o = f'{T}/{sp}/{c}/{os.path.splitext(f)[0]}.jpg'
    if not os.path.isfile(o):
        os.makedirs(os.path.dirname(o), exist_ok=True)
        Image.open(f'{S}/{sp}/{c}/{f}').convert('RGB').save(o + '.tmp', 'JPEG', quality=Q); os.replace(o + '.tmp', o); done += 1
    if time.time() - last > 15 or i == len(items):
        last = time.time(); print(f'  [jpeg q{Q}] {i}/{len(items)} (new {done})', flush=True)
n = {sp: sum(1 for x in items if x[0] == sp) for sp in ('train', 'val')}
print(f'JPEG DONE q{Q}: {n} -> {T}')
