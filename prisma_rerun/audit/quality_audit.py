"""B3: recompute quality on the SAVED 8-bit images and split the change into luma and chroma (read only).
Usage: quality_audit.py --clean DIR --out JSON --device cuda:0 name=protdir [name=protdir ...]
Per image: PNG mode/bit depth, PSNR-HVS-M on luma (Y = .299R+.587G+.114B, as protect.py and metrics.py),
MSE over RGB, MSE of Y, MSE of Cb and Cr (BT.601), L_inf; all in 8-bit levels. Means are compared with
the metrics_*.json that metrics.py wrote next to the protected folder, if present."""
import argparse, glob, json, os, sys
import numpy as np
import torch
from PIL import Image
from psnr_hvsm.torch import psnr_hvs_hvsm

ap = argparse.ArgumentParser()
ap.add_argument('--clean', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--device', default='cuda:0'); ap.add_argument('--limit', type=int, default=0)
ap.add_argument('sets', nargs='+')
a = ap.parse_args()
YW = np.array([0.299, 0.587, 0.114]); CB = np.array([-0.168736, -0.331264, 0.5]); CR = np.array([0.5, -0.418688, -0.081312])
clean = sorted((c, f) for c in os.listdir(a.clean) if os.path.isdir(os.path.join(a.clean, c)) for f in os.listdir(os.path.join(a.clean, c)))
if a.limit: clean = clean[:a.limit]
res = {}
for spec in a.sets:
    name, d = spec.split('=', 1)
    acc = dict(hv=[], mse=[], mse_y=[], mse_cb=[], mse_cr=[], linf=[]); modes = {}; missing = 0
    for i, (c, f) in enumerate(clean, 1):
        p = os.path.join(d, c, os.path.splitext(f)[0] + '.png')
        if not os.path.isfile(p): missing += 1; continue
        im = Image.open(p); modes[im.mode] = modes.get(im.mode, 0) + 1
        x = np.asarray(Image.open(os.path.join(a.clean, c, f)).convert('RGB')).astype(np.float64)
        z = np.asarray(im.convert('RGB')).astype(np.float64)
        if x.shape != z.shape: missing += 1; continue
        dd = z - x
        acc['mse'].append(float((dd ** 2).mean())); acc['linf'].append(float(np.abs(dd).max()))
        acc['mse_y'].append(float(((dd @ YW) ** 2).mean())); acc['mse_cb'].append(float(((dd @ CB) ** 2).mean()))
        acc['mse_cr'].append(float(((dd @ CR) ** 2).mean()))
        ya, yb = (x / 255) @ YW, (z / 255) @ YW
        h, w = ya.shape[0] // 8 * 8, ya.shape[1] // 8 * 8
        A = torch.from_numpy(ya[:h, :w])[None].to(a.device); Bt = torch.from_numpy(yb[:h, :w])[None].to(a.device)
        acc['hv'].append(float(psnr_hvs_hvsm(A, Bt, batch=True)[1][0]))
        if i % 250 == 0 or i == len(clean):
            print(f'  [{name}] {i}/{len(clean)}  hv {np.mean(acc["hv"]):.3f}  mse {np.mean(acc["mse"]):.2f}', flush=True)
    r = {k: float(np.mean([v for v in vs if np.isfinite(v)])) if vs else None for k, vs in acc.items()}
    r.update(n=len(acc['mse']), missing=missing, png_modes=modes, dir=d)
    mj = sorted(glob.glob(os.path.join(os.path.dirname(d.rstrip('/')), f'metrics_{os.path.basename(d.rstrip("/"))}.json')))
    if mj:
        s = json.load(open(mj[0])).get('summary', {})
        r['metrics_py'] = {k: s[k]['mean'] for k in ('psnr_hvsm', 'mse', 'linf', 'ssim', 'lpips') if k in s and isinstance(s[k], dict)}
        r['metrics_file'] = mj[0]
    res[name] = r
    print(f"{name:20s} n={r['n']} missing={missing} modes={modes} PSNR-HVS-M {r['hv']:.3f} MSE {r['mse']:.3f} "
          f"(Y {r['mse_y']:.3f}, Cb {r['mse_cb']:.3f}, Cr {r['mse_cr']:.3f}) Linf {r['linf']:.2f}  metrics.py: {r.get('metrics_py')}", flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(res, open(a.out, 'w'), indent=1)
print('QUALITY AUDIT DONE ->', a.out)
