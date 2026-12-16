"""PRISMA Stage 2: generate protected images.

--mode published  reproduces PRISMA.ipynb exactly as it was run for the paper:
    * features = L2-normalised output of the surrogate whose last layer is replaced by a randomly
      initialised, fixed Linear(1024, 1024) (seeded), inputs ImageNet-normalised;
    * gradient ASCENT on -cos(f, target) (images are pushed AWAY from the target vector);
    * + 1e-6 * |PSNR_Y - PSNR_Y(init)| term; stop when the BATCH-MEAN luma PSNR <= 40.5 dB.
--mode corrected  fixes the formulation so it matches the paper's description:
    * features = pooled backbone features of the trained surrogate (the space the targets live in),
      no ImageNet normalisation (the surrogate was trained without it);
    * images are pulled TOWARDS the target vector (maximise cosine similarity);
    * no PSNR term in the objective; per-IMAGE stopping at the same luma-PSNR threshold.
Ablation switches apply to either mode: --no-momentum, --no-smoothing, --no-augment.

Example:
  python protect.py --model runs/surrogate/model.pt --targets runs/targets_ntic1.pth \
      --src DATA/train --dst OUT/train --mode published --device cuda:0
"""
import argparse
import csv
import math
import os
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from common import build_model, gap_features, list_images, seed_all

IMAGENET_NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def gaussian_kernel(channels, sigma, ksize, device):
    ax = torch.arange(ksize, dtype=torch.float32, device=device) - (ksize - 1) / 2
    g = torch.exp(-(ax / sigma) ** 2 / 2)
    k = torch.outer(g, g)
    k = (k / k.sum()).view(1, 1, ksize, ksize).repeat(channels, 1, 1, 1)
    return k


def psnr_y(a, b):
    """Per-image PSNR on the luma channel (Y = 0.299R + 0.587G + 0.114B), range [0,1]; same as the notebook."""
    w = torch.tensor([0.299, 0.587, 0.114], device=a.device).view(1, 3, 1, 1)
    ya, yb = (a * w).sum(1), (b * w).sum(1)
    mse = ((ya - yb) ** 2).mean(dim=(1, 2))
    return 20 * torch.log10(1.0 / torch.sqrt(mse + 1e-10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--targets', required=True)
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--mode', choices=['published', 'corrected'], default='published')
    ap.add_argument('--no-momentum', action='store_true')
    ap.add_argument('--no-smoothing', action='store_true')
    ap.add_argument('--no-augment', action='store_true')
    ap.add_argument('--alpha', type=float, default=2 / 255)
    ap.add_argument('--eps', type=float, default=8 / 255)
    ap.add_argument('--decay', type=float, default=1.0)
    ap.add_argument('--max-steps', type=int, default=1000)
    ap.add_argument('--psnr-thr', type=float, default=40.5, help='luma PSNR stopping threshold (dB)')
    ap.add_argument('--num-classes', type=int, default=0, help='surrogate classifier size if != number of targets')
    ap.add_argument('--stop', choices=['psnr_y', 'psnrhvsm'], default='psnr_y',
                    help='per-image stop: luma PSNR (default, as before) or PSNR-HVS-M (corrected mode only)')
    ap.add_argument('--hvsm-thr', type=float, default=35.8, help='PSNR-HVS-M floor (dB) for --stop psnrhvsm')
    ap.add_argument('--shard', default='0/1', help='i/n: process batches i, i+n, ... (resume and split across GPUs)')
    ap.add_argument('--sigma', type=float, default=1.5)
    ap.add_argument('--ksize', type=int, default=5)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--limit', type=int, default=0, help='smoke test: only the first N images')
    ap.add_argument('--mom-norm', action='store_true', help='step alpha*mom/||mom||_2 per image')
    ap.add_argument('--ti-grad', type=int, default=0, help='blur the gradient with a KxK Gaussian (sigma --sigma) before normalisation')
    ap.add_argument('--sign-step', action='store_true', help='MI-FGSM: L1 (mean-abs) normalisation and sign step')
    a = ap.parse_args()

    pub = a.mode == 'published'
    decay = 0.0 if a.no_momentum else a.decay
    dev = torch.device(a.device)
    seed_all(a.seed)
    use_hvsm = a.stop == 'psnrhvsm'
    if use_hvsm and pub:
        raise SystemExit('--stop psnrhvsm is only for --mode corrected')
    if use_hvsm:
        from psnr_hvsm.torch import psnr_hvs_hvsm as _hvsm_pt
    _yw = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float64, device=dev)

    def luma8(t):  # (N,3,H,W) float in [0,1] -> luma of the 8-bit image protect.py saves (floor, as astype(uint8))
        q = torch.floor(t.detach().clamp(0, 1).double() * 255) / 255
        return q.permute(0, 2, 3, 1) @ _yw

    def hvsm(ya, yb):  # per-image PSNR-HVS-M, identical to metrics.py (checked with check_hvsm.py)
        h, w = ya.shape[-2] // 8 * 8, ya.shape[-1] // 8 * 8
        return _hvsm_pt(ya[..., :h, :w], yb[..., :h, :w], batch=True)[1]

    targets = torch.load(a.targets, map_location='cpu')
    names = sorted(targets)
    enc = build_model('convnext_base', a.num_classes or len(names), pretrained=False)
    enc.load_state_dict(torch.load(a.model, map_location='cpu'))
    if pub:
        enc.classifier[2] = nn.Linear(1024, 1024)  # random, fixed: as in PRISMA.ipynb
    enc.to(dev).eval()
    for p in enc.parameters():
        p.requires_grad_(False)

    def features(x):
        f = enc(x) if pub else gap_features(enc, x)
        return F.normalize(f, p=2, dim=1)

    aug = [] if a.no_augment else [transforms.RandomHorizontalFlip()]
    aug += [transforms.Resize(224)]
    if not a.no_augment:
        aug += [transforms.ColorJitter(0.4, 0.4, 0.4, 0.4), transforms.RandomRotation(5)]
    if pub:
        aug += [IMAGENET_NORM]
    aug = transforms.Compose(aug)
    kern = gaussian_kernel(3, a.sigma, a.ksize, dev)
    kern_ti = gaussian_kernel(3, a.sigma, a.ti_grad, dev) if a.ti_grad else None

    def objective(adv, tgt, x0, psnr0):
        t = torch.stack([aug(im) for im in adv])
        if not a.no_smoothing:
            t = F.conv2d(t, kern, groups=3, padding='same')
        cos = F.cosine_similarity(features(t), tgt, dim=1)
        if pub:
            j = -cos.mean()
            p = psnr_y(adv, x0).mean()
            j = j + 1e-6 * torch.abs(p - psnr0)
        else:
            j = cos.mean()
        return j, cos.detach()

    items = list_images(a.src)
    if a.limit:
        items = items[:a.limit]
    # batch only images of identical size
    by_size = defaultdict(list)
    for path, cls in items:
        h, w = cv2.imread(path, cv2.IMREAD_UNCHANGED).shape[:2]
        by_size[(h, w)].append((path, cls))
    batches = [v[i:i + a.bs] for v in by_size.values() for i in range(0, len(v), a.bs)]
    si, sn = (int(v) for v in a.shard.split('/'))
    batches = batches[si::sn]
    def outp(p, c):
        return os.path.join(a.dst, c, os.path.splitext(os.path.basename(p))[0] + '.png')
    def finished(batch):
        return all(os.path.isfile(outp(p, c)) and cv2.imread(outp(p, c)) is not None for p, c in batch)
    todo = [b for b in batches if not finished(b)]
    print(f'shard {si}/{sn}: {len(batches)} batches, {len(batches) - len(todo)} already done, {len(todo)} to do', flush=True)
    batches = todo

    os.makedirs(a.dst, exist_ok=True)
    log = open(os.path.join(a.dst, '_protect_log.csv' if sn == 1 else f'_protect_log_s{si}of{sn}.csv'), 'a', newline='')
    wr = csv.writer(log)
    wr.writerow(['path', 'class', 'steps', 'psnr_y_final', 'cos_final', 'psnr_hvsm_final'])
    t_start = time.time()
    total_steps = 0
    for bi, batch in enumerate(batches):
        x0 = torch.stack([torch.from_numpy(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
                          for p, _ in batch]).to(dev)
        tgt = torch.stack([targets[c] for _, c in batch]).to(dev).float()
        adv = x0.clone()
        mom = torch.zeros_like(x0)
        n = len(batch)
        active = torch.ones(n, dtype=torch.bool, device=dev)
        steps = torch.zeros(n, dtype=torch.long, device=dev)
        psnr0 = psnr_y(x0, x0).mean()
        hv_last = torch.full((n,), 100.0, device=dev, dtype=torch.float64)
        y0 = luma8(x0) if use_hvsm else None
        cos = torch.zeros(n, device=dev)
        for step in range(a.max_steps):
            adv.requires_grad_(True)
            j, cos = objective(adv, tgt, x0, psnr0)
            pre = psnr_y(adv.detach(), x0)
            g, = torch.autograd.grad(j, adv)
            if a.ti_grad:
                g = F.conv2d(g, kern_ti, groups=3, padding='same')
            if a.sign_step:
                g = g / (g.abs().flatten(1).mean(dim=1).view(-1, 1, 1, 1) + 1e-12)
            else:
                g = g / (g.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-12)
            mom = g + decay * mom
            if a.sign_step:
                stp = mom.sign()
            elif a.mom_norm:
                stp = mom / (mom.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-12)
            else:
                stp = mom
            new = torch.clamp(x0 + torch.clamp(adv.detach() + a.alpha * stp - x0, -a.eps, a.eps), 0, 1)
            if use_hvsm:
                ok = torch.zeros_like(active)
                idx = active.nonzero().flatten()
                if len(idx):
                    hv = hvsm(luma8(new[idx]), y0[idx])
                    good = hv >= a.hvsm_thr
                    ok[idx] = good
                    hv_last[idx] = torch.where(good, hv, hv_last[idx])
                adv = torch.where(ok.view(-1, 1, 1, 1), new, adv.detach())
                steps += ok.long()
                active &= ok
                if not active.any():
                    break
                continue
            m = active.view(-1, 1, 1, 1)
            adv = torch.where(m, new, adv.detach())
            steps += active.long()
            if pub:  # batch-mean stop, checked on the pre-update PSNR as in the notebook
                if pre.mean() <= a.psnr_thr:
                    break
            else:
                active &= pre > a.psnr_thr
                if not active.any():
                    break
        total_steps += steps.max().item()
        fin = psnr_y(adv, x0)
        for k, (p, c) in enumerate(batch):
            arr = (adv[k].permute(1, 2, 0).cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            od = os.path.join(a.dst, c)
            os.makedirs(od, exist_ok=True)
            cv2.imwrite(os.path.join(od, os.path.splitext(os.path.basename(p))[0] + '.png'),
                        cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
            wr.writerow([p, c, steps[k].item(), round(fin[k].item(), 3), round(cos[k].item(), 4),
                         round(hv_last[k].item(), 3) if use_hvsm else ''])
        log.flush()
        el = time.time() - t_start
        print(f'batch {bi + 1}/{len(batches)}  steps {steps.max().item()}  psnr_y {fin.mean():.2f}  '
              + (f'psnr_hvsm min {hv_last.min():.2f} mean {hv_last.mean():.2f}  ' if use_hvsm else '') +
              f''
              f'elapsed {el / 60:.1f} min  eta {el / (bi + 1) * (len(batches) - bi - 1) / 60:.1f} min', flush=True)
    log.close()
    with open(os.path.join(a.dst, '_protect_summary.txt' if sn == 1 else f'_protect_summary_s{si}of{sn}.txt'), 'w') as f:
        f.write(f'{vars(a)}\nimages {len(items)} batches {len(batches)} mean_steps_per_batch '
                f'{total_steps / max(1, len(batches)):.1f} minutes {(time.time() - t_start) / 60:.1f}\n')


if __name__ == '__main__':
    main()
