"""Check that the psnr_hvsm torch backend (GPU) reproduces the CPU value metrics.py reports.

Same inputs as metrics.py: luma Y = RGB @ [0.299, 0.587, 0.114], float64 in [0, 1].
Compares psnr_hvsm.numpy.psnr_hvs_hvsm (what metrics.py calls) with psnr_hvsm.torch.psnr_hvs_hvsm on
clean/protected pairs: a random sample plus every image whose size is not 1024x1024.
GPU input is cropped to whole 8x8 tiles (the torch code reshapes into tiles).
PASS = every image within --tol dB. Also times one batch of --bs images, as protect.py would call it.

  python check_hvsm.py --clean ~/PRISMA/PRISMA_data/train --prot ~/PRISMA/runs/prot_corrected/train --device cuda:0
"""
import argparse
import os
import random
import time

import numpy as np
import torch
from PIL import Image

from common import list_images
from psnr_hvsm.numpy import psnr_hvs_hvsm as hvsm_np
from psnr_hvsm.torch import psnr_hvs_hvsm as hvsm_pt

YW = np.array([0.299, 0.587, 0.114])


def luma(p):
    return (np.asarray(Image.open(p).convert('RGB')).astype(np.float64) / 255) @ YW


def gpu_hvsm(ya, yb, dev):
    """Per-image PSNR-HVS-M on GPU for a batch of equally sized luma images (N,H,W), cropped to whole tiles."""
    h, w = ya.shape[-2] // 8 * 8, ya.shape[-1] // 8 * 8
    a = ya[..., :h, :w].to(dev, torch.float64)
    b = yb[..., :h, :w].to(dev, torch.float64)
    return hvsm_pt(a, b, batch=True)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clean', required=True)
    ap.add_argument('--prot', required=True)
    ap.add_argument('--n', type=int, default=280)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--tol', type=float, default=0.01)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    dev = torch.device(a.device)

    pairs = []
    for c, cls in list_images(a.clean):
        p = os.path.join(a.prot, cls, os.path.splitext(os.path.basename(c))[0] + '.png')
        if os.path.exists(p):
            pairs.append((c, p))
    print(f'{len(pairs)} matched pairs', flush=True)
    odd = [pp for pp in pairs if Image.open(pp[0]).size != (1024, 1024)]
    rest = [pp for pp in pairs if pp not in set(odd)]
    random.Random(42).shuffle(rest)
    sample = odd + rest[:a.n]
    print(f'checking {len(sample)} pairs ({len(odd)} not 1024x1024)', flush=True)

    worst, fails, sizes = 0.0, [], {}
    for i, (c, p) in enumerate(sample, 1):
        ya, yb = luma(c), luma(p)
        if ya.shape != yb.shape:
            fails.append((p, 'shape mismatch')); continue
        v_np = float(hvsm_np(ya, yb)[1])
        v_pt = float(gpu_hvsm(torch.from_numpy(ya)[None], torch.from_numpy(yb)[None], dev)[0])
        d = abs(v_np - v_pt)
        worst = max(worst, d)
        sizes[ya.shape] = sizes.get(ya.shape, 0) + 1
        if d > a.tol:
            fails.append((p, f'cpu {v_np:.4f} gpu {v_pt:.4f} diff {d:.4f} size {ya.shape}'))
        if i % 25 == 0 or i == len(sample):
            print(f'  {i}/{len(sample)}  worst diff so far {worst:.5f} dB  fails {len(fails)}', flush=True)

    # timing: one batch of bs same-size images, as in protect.py
    same = [pp for pp in rest if Image.open(pp[0]).size == (1024, 1024)][:a.bs]
    if same:
        A = torch.stack([torch.from_numpy(luma(c)) for c, _ in same])
        B = torch.stack([torch.from_numpy(luma(p)) for _, p in same])
        gpu_hvsm(A, B, dev); torch.cuda.synchronize(dev)
        t = time.time()
        for _ in range(5):
            gpu_hvsm(A, B, dev)
        torch.cuda.synchronize(dev)
        ms = (time.time() - t) / 5 * 1000
        print(f'GPU time per batch of {len(same)} images (1024x1024): {ms:.1f} ms')

    print('sizes checked:', {f'{k[0]}x{k[1]}': v for k, v in sorted(sizes.items())})
    print(f'worst |cpu - gpu| = {worst:.5f} dB over {len(sample) - len([f for f in fails if f[1] == "shape mismatch"])} images')
    for f in fails[:20]:
        print('  FAIL', f[0], f[1])
    print('*****  PRINT FOR ME  *****')
    print('RESULT:', 'PASS' if not fails else f'FAIL ({len(fails)} images)', f'worst {worst:.5f} dB, tol {a.tol}')
    print('*****')


if __name__ == '__main__':
    main()
