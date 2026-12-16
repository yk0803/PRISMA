"""Image-quality metrics between clean and protected images: PSNR-HVS-M, luma PSNR, SSIM, MSE, LPIPS.

Protected files are matched by <class>/<stem>.png. Lowkey outputs that are smaller than the original
are scored twice: original downscaled to the output size, and output upscaled (bicubic) to the original.

  python metrics.py --clean DATA/train --prot OUT/train --out OUT/metrics_train.json --device cuda:0
"""
import argparse
import json
import os
from multiprocessing import Pool

import numpy as np
import torch
from PIL import Image
from psnr_hvsm import psnr_hvs_hvsm
from skimage.metrics import structural_similarity

from common import list_images

YW = np.array([0.299, 0.587, 0.114])


def load(p):
    return np.asarray(Image.open(p).convert('RGB')).astype(np.float64) / 255


def cpu_metrics(pair):
    c, p = pair
    x, z = load(c), load(p)
    out = {}
    variants = [('', x, z)]
    if x.shape != z.shape:
        h, w = z.shape[:2]
        xd = np.asarray(Image.fromarray((x * 255).round().astype(np.uint8)).resize((w, h), Image.BICUBIC)) / 255
        zu = np.asarray(Image.fromarray((z * 255).round().astype(np.uint8)).resize(x.shape[1::-1], Image.BICUBIC)) / 255
        variants = [('_at_output_res', xd, z), ('_at_original_res', x, zu)]
    for tag, a, b in variants:
        ya, yb = a @ YW, b @ YW
        mse_y = np.mean((ya - yb) ** 2)
        out['psnr_y' + tag] = float(20 * np.log10(1 / np.sqrt(mse_y + 1e-10)))
        out['psnr_hvsm' + tag] = float(psnr_hvs_hvsm(ya, yb)[1])
        out['ssim' + tag] = float(structural_similarity(a, b, channel_axis=2, data_range=1.0))
        out['mse' + tag] = float(np.mean((a - b) ** 2) * 255 ** 2)
        out['linf' + tag] = float(np.abs(a - b).max() * 255)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clean', required=True)
    ap.add_argument('--prot', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()

    pairs = []
    for c, cls in list_images(a.clean):
        p = os.path.join(a.prot, cls, os.path.splitext(os.path.basename(c))[0] + '.png')
        if os.path.exists(p):
            pairs.append((c, p))
    print(f'{len(pairs)} matched pairs')
    with Pool(a.workers) as pool:
        rows = pool.map(cpu_metrics, pairs, chunksize=8)

    import lpips
    net = lpips.LPIPS(net='alex', verbose=False).to(a.device).eval()
    with torch.no_grad():
        for (c, p), r in zip(pairs, rows):
            x, z = load(c), load(p)
            if x.shape != z.shape:
                z = np.asarray(Image.fromarray((z * 255).round().astype(np.uint8)).resize(x.shape[1::-1], Image.BICUBIC)) / 255
            t = lambda v: torch.from_numpy(v).permute(2, 0, 1)[None].float().to(a.device) * 2 - 1
            r['lpips'] = float(net(t(x), t(z)).item())

    keys = sorted(rows[0])
    summary = {k: {'mean': float(np.mean([r[k] for r in rows])), 'std': float(np.std([r[k] for r in rows]))} for k in keys}
    summary['n'] = len(rows)
    json.dump({'summary': summary, 'per_image': dict(zip([p for _, p in pairs], rows))}, open(a.out, 'w'), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
