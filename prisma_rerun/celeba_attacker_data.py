"""Disjoint-data attacker set from aligned CelebA (reverse-attack experiment, R3).

1. keep CelebA identities with >= --min-imgs images;
2. drop identities that may also be MTF/minors celebrities: FaceNet (VGGFace2) centroid of each CelebA
   identity vs each identity of our training set; drop a CelebA identity if its max cosine >= --tau
   (counts for several tau are printed so the choice is visible);
3. per identity, --val-frac of the images to val (at least 2), rest to train; symlinks, no copies.

  python celeba_attacker_data.py --celeba ~/PoPETs/CelebA --ours ~/PRISMA/PRISMA_data/train \
      --out ~/PRISMA/runs/celeba_attacker_data --device cuda:0
"""
import argparse
import json
import os
import random
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from facenet_pytorch import InceptionResnetV1
from PIL import Image

from common import list_images


def load160(p):
    im = Image.open(p).convert('RGB').resize((160, 160), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(im, dtype=np.float32)).permute(2, 0, 1)
    return (x - 127.5) / 128.0  # facenet_pytorch fixed_image_standardization


@torch.no_grad()
def centroids(groups, net, dev, per_id, tag):
    keys, out = sorted(groups), []
    for i, k in enumerate(keys, 1):
        files = groups[k][:per_id]
        e = net(torch.stack([load160(f) for f in files]).to(dev))
        out.append(F.normalize(F.normalize(e, dim=1).mean(0), dim=0).cpu())
        if i % 200 == 0 or i == len(keys):
            print(f'  {tag}: {i}/{len(keys)} identities embedded', flush=True)
    return keys, torch.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--celeba', required=True, help='folder with img_align_celeba/ and identity_CelebA.txt')
    ap.add_argument('--ours', required=True, help='our training set (ImageFolder): identities to keep out')
    ap.add_argument('--out', required=True)
    ap.add_argument('--min-imgs', type=int, default=30)
    ap.add_argument('--tau', type=float, default=0.6)
    ap.add_argument('--per-id', type=int, default=8, help='images per identity for the centroid')
    ap.add_argument('--val-frac', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    dev = torch.device(a.device)
    rng = random.Random(a.seed)

    img_dir = os.path.join(a.celeba, 'img_align_celeba')
    by_id = defaultdict(list)
    for line in open(os.path.join(a.celeba, 'identity_CelebA.txt')):
        f, i = line.split()
        p = os.path.join(img_dir, f)
        if os.path.exists(p):
            by_id[i].append(p)
    keep = {i: sorted(v) for i, v in by_id.items() if len(v) >= a.min_imgs}
    print(f'CelebA: {len(by_id)} identities; {len(keep)} with >= {a.min_imgs} images ({sum(map(len, keep.values()))} images)')

    ours = defaultdict(list)
    for p, c in list_images(a.ours):
        ours[c].append(p)
    print(f'ours: {len(ours)} identities')

    net = InceptionResnetV1(pretrained='vggface2').eval().to(dev)
    for v in keep.values():
        rng.shuffle(v)
    ck, ce = centroids(keep, net, dev, a.per_id, 'CelebA')
    ok, oe = centroids(ours, net, dev, a.per_id, 'ours')
    mx = (ce @ oe.T).max(1).values.numpy()
    for t in (0.5, 0.6, 0.7, 0.8):
        print(f'  tau={t}: drop {(mx >= t).sum():5d} CelebA identities (max cosine to one of ours >= {t})')
    kept = [k for k, m in zip(ck, mx) if m < a.tau]
    print(f'using tau={a.tau}: {len(kept)} identities kept')

    n_tr = n_va = 0
    for k in kept:
        files = sorted(keep[k])
        rng.shuffle(files)
        nv = max(2, int(round(a.val_frac * len(files))))
        for split, part in (('val', files[:nv]), ('train', files[nv:])):
            d = os.path.join(a.out, split, f'celeba_{k}')
            os.makedirs(d, exist_ok=True)
            for f in part:
                t = os.path.join(d, os.path.basename(f))
                if not os.path.lexists(t):
                    os.symlink(f, t)
            n_tr += len(part) if split == 'train' else 0
            n_va += len(part) if split == 'val' else 0
    json.dump({'min_imgs': a.min_imgs, 'tau': a.tau, 'identities': len(kept), 'train': n_tr, 'val': n_va,
               'dropped_by_tau': {str(t): int((mx >= t).sum()) for t in (0.5, 0.6, 0.7, 0.8)}},
              open(os.path.join(a.out, 'build.json'), 'w'), indent=1)
    print(f'built {a.out}: {len(kept)} identities, train {n_tr}, val {n_va}')


if __name__ == '__main__':
    main()
