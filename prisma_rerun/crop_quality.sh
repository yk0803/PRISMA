#!/usr/bin/env bash
# Quality of PRISMA / Fawkes / LowKey on 112x112 aligned face crops (same transform per image for all methods).
# Resumable: existing crops and metrics are skipped.  Knobs: PRISMA_PROT, NW (CPU workers), GPU.
set -uo pipefail
cd "$(dirname "$0")"
export PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
DATA=${DATA:-$HOME/PRISMA/PRISMA_data}; RUNS=${RUNS:-$HOME/PRISMA/runs}
SUPP="$HOME/PRISMA/lowkey_src/supp material"
PRISMA_PROT=${PRISMA_PROT:-$RUNS/prot_corrected/train}
CROP=$RUNS/crops112; GPU=${GPU:-1}; NW=${NW:-16}
for d in "$PRISMA_PROT" "$RUNS/prot_fawkes/train" "$RUNS/prot_lowkey/train"; do
  [ -d "$d" ] || { echo "!! missing $d -- rerun with PRISMA_PROT=<dir>. Candidates:"; ls -d "$RUNS"/prot_*/train 2>/dev/null; exit 1; }
done
mkdir -p "$CROP"
if [ ! -f "$CROP/.done" ]; then
python - "$DATA/train" "$CROP" "$SUPP" "$NW" "$PRISMA_PROT" "$RUNS/prot_fawkes/train" "$RUNS/prot_lowkey/train" <<'PY'
import os, sys, glob, time, warnings
warnings.filterwarnings('ignore')
import numpy as np
from multiprocessing import get_context
src, crop, supp, nw = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
prots = dict(prisma=sys.argv[5], fawkes=sys.argv[6], lowkey=sys.argv[7])
_l = np.load
def _load(f, *a, **k):
    k.setdefault('allow_pickle', True)
    if isinstance(f, str) and not os.path.exists(f):
        alt = os.path.join(supp, 'align', os.path.basename(f))
        if os.path.exists(alt): f = alt
    return _l(f, *a, **k)
np.load = _load
os.chdir(supp); sys.path.insert(0, supp); sys.path.append(os.path.join(supp, 'align'))
import torch; torch.set_num_threads(1)
import cv2
from PIL import Image
from align.detector import detect_faces
from align.align_trans import get_reference_facial_points, warp_and_crop_face
ref = get_reference_facial_points(default_square=True)
items = [(c, f) for c in sorted(os.listdir(src)) if os.path.isdir(os.path.join(src, c))
         for f in sorted(os.listdir(os.path.join(src, c))) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

def find(d, c, stem):
    h = glob.glob(os.path.join(glob.escape(os.path.join(d, c)), glob.escape(stem) + '.*'))
    return h[0] if h else None

def job(cf):
    c, f = cf; stem = os.path.splitext(f)[0]
    outs = {k: os.path.join(crop, k, c, stem + '.png') for k in ['clean', *prots]}
    if all(os.path.exists(o) for o in outs.values()): return 'skip'
    img = Image.open(os.path.join(src, c, f)).convert('RGB')
    try:
        with torch.no_grad(): _, lm = detect_faces(img)
        if len(lm) == 0: return f'noface {c}/{f}'
    except Exception:
        return f'noface {c}/{f}'
    pts = [[lm[0][j], lm[0][j + 5]] for j in range(5)]
    _, tfm = warp_and_crop_face(np.array(img), pts, ref, crop_size=(112, 112))
    ims = {'clean': img}
    for k, d in prots.items():
        p = find(d, c, stem)
        if p is None: return f'missing {k} {c}/{f}'
        im = Image.open(p).convert('RGB')
        if im.size != img.size: return f'size {k} {im.size} vs {img.size} {c}/{f}'
        ims[k] = im
    for k, im in ims.items():
        os.makedirs(os.path.dirname(outs[k]), exist_ok=True)
        Image.fromarray(cv2.warpAffine(np.array(im), tfm, (112, 112))).save(outs[k])
    return 'ok'

if __name__ == '__main__':
    t0, bad = time.time(), []
    with get_context('fork').Pool(nw) as pool:
        for i, r in enumerate(pool.imap_unordered(job, items, chunksize=8), 1):
            if r not in ('ok', 'skip'): bad.append(r)
            if i % 200 == 0 or i == len(items):
                print(f'[crop] {i}/{len(items)}  problems {len(bad)}  {(time.time() - t0) / 60:.1f} min', flush=True)
    open(os.path.join(crop, '_problems.txt'), 'w').write('\n'.join(bad))
    kinds = {}
    for b in bad: kinds[b.split()[0]] = kinds.get(b.split()[0], 0) + 1
    print('[crop] done; problems by kind:', kinds or 'none')
    if not any(b.startswith(('missing', 'size')) for b in bad):
        open(os.path.join(crop, '.done'), 'w').close()
    else:
        print('!! missing/size problems: see', os.path.join(crop, '_problems.txt')); sys.exit(1)
PY
[ $? -eq 0 ] || exit 1
fi
for m in prisma fawkes lowkey; do
  [ -f "$CROP/metrics_$m.json" ] || python metrics.py --clean "$CROP/clean" --prot "$CROP/$m" \
      --out "$CROP/metrics_$m.json" --device cuda:$GPU > "$CROP/metrics_$m.log" 2>&1 \
      || { echo "!! metrics $m failed (see $CROP/metrics_$m.log)"; exit 1; }
  echo "[metrics] $m done"
done
python - "$CROP" <<'PY'
import json, sys
C = sys.argv[1]; out = {'n_crops_problems': sum(1 for l in open(f'{C}/_problems.txt') if l.strip())}
for m in ['prisma', 'fawkes', 'lowkey']:
    s = json.load(open(f'{C}/metrics_{m}.json'))['summary']
    out[m] = {k: round(v['mean'], 4) for k, v in s.items() if isinstance(v, dict)}
print('=== PASTE THIS BACK (crops 112) ===')
print(json.dumps(out, indent=1))
PY
