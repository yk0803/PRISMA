"""F: 8-bit conversion in protect.py and decoding of the originals (protect.py: cv2.imread; metrics.py: PIL).
Reads only. Reports: the code lines; float32 simulation of an update clipped at +-eps followed by the saved
conversion (astype(uint8) truncates); decoder agreement on the originals; histogram of saved-minus-original levels
for the PRISMA training set under both decoders; per-image L_inf under both decoders.
Usage: fcheck.py CODE DATA PROTDIR OUTJSON"""
import json, os, re, sys, time
import numpy as np, cv2, torch
from PIL import Image
CODE, D, PD, OUTF = sys.argv[1:5]
res = {}
src = open(os.path.join(CODE, 'protect.py')).read().splitlines()
res['protect_lines'] = {i + 1: l.strip() for i, l in enumerate(src) if re.search(r'astype\(np.uint8\)|torch.floor|cv2.imread\(p\)|clamp\(adv', l)}
res['metrics_lines'] = {i + 1: l.strip() for i, l in enumerate(open(os.path.join(CODE, 'metrics.py')).read().splitlines())
                        if re.search(r'Image.open|linf', l)}
# float32 simulation: x0 = k/255, target far away in both directions, step clipped at eps, saved with truncation or rounding
k = torch.arange(256, dtype=torch.float32); x0 = k / 255; eps = 8 / 255
sim = {}
for sgn in (1, -1):
    adv = torch.clamp(x0 + sgn * 1.0, 0, 1)
    new = torch.clamp(x0 + torch.clamp(adv - x0, -eps, eps), 0, 1)
    ok = (k >= 8) & (k <= 247)
    tr = (new * 255).clamp(0, 255).numpy().astype(np.uint8).astype(int) - k.numpy().astype(int)
    rd = np.round(new.numpy() * 255).astype(int) - k.numpy().astype(int)
    sim['+eps' if sgn > 0 else '-eps'] = dict(truncate_levels=dict(zip(*[x.tolist() for x in np.unique(tr[ok.numpy()], return_counts=True)])),
                                              round_levels=dict(zip(*[x.tolist() for x in np.unique(rd[ok.numpy()], return_counts=True)])))
res['float32_sim_k8_to_247'] = {s: {kk: {str(a): b for a, b in v.items()} for kk, v in d.items()} for s, d in sim.items()}
# decoders and saved images
items = sorted((c, f) for c in os.listdir(f'{D}/train') if os.path.isdir(f'{D}/train/{c}') for f in os.listdir(f'{D}/train/{c}')
               if f.lower().endswith(('.jpg', '.jpeg', '.png')))
H = {'cv2': np.zeros(41, np.int64), 'pil': np.zeros(41, np.int64)}
linf = {'cv2': [], 'pil': []}; dec_diff = []; shape_diff = 0; exif_rot = 0; neg9 = pos9 = 0; t0 = last = time.time()
for i, (c, f) in enumerate(items, 1):
    p = f'{D}/train/{c}/{f}'; q = f'{PD}/{c}/{os.path.splitext(f)[0]}.png'
    xc = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB).astype(np.int16)
    im = Image.open(p); o = im.getexif().get(274, 1) if hasattr(im, 'getexif') else 1; exif_rot += int(o not in (0, 1))
    xp = np.asarray(im.convert('RGB')).astype(np.int16)
    if xc.shape != xp.shape: shape_diff += 1; dec_diff.append(-1)
    else: dec_diff.append(int(np.abs(xc - xp).max()))
    if not os.path.isfile(q): continue
    z = np.asarray(Image.open(q).convert('RGB')).astype(np.int16)
    for nm, x in (('cv2', xc), ('pil', xp)):
        if x.shape != z.shape: continue
        d = z - x; linf[nm].append(int(np.abs(d).max()))
        H[nm] += np.bincount(np.clip(d, -20, 20).ravel() + 20, minlength=41)
        if nm == 'cv2': neg9 += int((d <= -9).any()); pos9 += int((d >= 9).any())
    if time.time() - last > 15 or i == len(items):
        last = time.time(); print(f'  [F] {i}/{len(items)}  eta {(last - t0) / i * (len(items) - i) / 60:.1f} min', flush=True)
dd = np.array(dec_diff)
res['decoders'] = dict(images=len(items), shape_differs=shape_diff, exif_orientation_not_1=exif_rot,
                       pixel_identical=int((dd == 0).sum()), max_abs_level_diff=int(dd.max()), images_differing=int((dd > 0).sum()))
for nm in H:
    h = H[nm]; tot = h.sum()
    res[f'saved_minus_original_{nm}'] = dict(levels={str(v - 20): int(h[v]) for v in range(41) if h[v]},
                                            mean_level=float(((np.arange(41) - 20) * h).sum() / tot),
                                            linf_mean=float(np.mean(linf[nm])), linf_counts={str(v): int(n) for v, n in zip(*np.unique(linf[nm], return_counts=True))})
res['images_with_a_level_at_-9_or_below_cv2'] = neg9; res['images_with_a_level_at_+9_or_above_cv2'] = pos9
json.dump(res, open(OUTF, 'w'), indent=1); print(json.dumps({k: v for k, v in res.items() if k != 'protect_lines'}, indent=1)[:3000])
print('F DONE ->', OUTF)
