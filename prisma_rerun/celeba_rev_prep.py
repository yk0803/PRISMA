"""Reverse attack with a disjoint-data attacker (R3): per-probe PRISMA targets from the attacker's own model.

The attacker's ConvNeXt was trained on CelebA identities only. For each clean probe (identity unknown to
the attacker) the model's NTIC most probable CelebA identities are taken, and the target is the mean
pooled feature of all attacker-training images of those identities (PRISMA Stage 1, per probe, with no
true class to exclude because the probe's identity is not among the attacker's classes).

Writes, for protect.py (which picks the target by folder name):
  OUT/src/<key>/<file>      symlink to each probe, one folder per probe (key = <class>__<stem>)
  OUT/targets.pth           {key: 1024-d target}
  OUT/probes.json           {key: [true class, stem, chosen CelebA identities]}
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from common import build_model, gap_features, image_folder, list_images, EVAL_TF
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='attacker ConvNeXt (train_fr.py output)')
    ap.add_argument('--train', required=True, help='attacker training set (CelebA ImageFolder)')
    ap.add_argument('--probes', required=True, help='our clean probe set (ImageFolder)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--ntic', type=int, default=2)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    dev = torch.device(a.device)

    ds = image_folder(a.train)
    K = len(ds.classes)
    model = build_model('convnext_base', K, pretrained=False)
    model.load_state_dict(torch.load(a.model, map_location='cpu'))
    model.to(dev).eval()

    sums = torch.zeros(K, 1024, dtype=torch.float64)
    cnt = torch.zeros(K, dtype=torch.float64)
    with torch.no_grad():
        n = 0
        for x, y in DataLoader(ds, batch_size=64, shuffle=False, num_workers=6):
            f = gap_features(model, x.to(dev)).double().cpu()
            sums.index_add_(0, y, f)
            cnt.index_add_(0, y, torch.ones(len(y), dtype=torch.float64))
            n += len(y)
            if n % 6400 < 64:
                print(f'  class features: {n}/{len(ds)}', flush=True)
    print(f'class features done: {K} attacker identities, {int(cnt.sum())} images', flush=True)

    probes = list_images(a.probes)
    targets, meta = {}, {}
    os.makedirs(os.path.join(a.out, 'src'), exist_ok=True)
    with torch.no_grad():
        for i in range(0, len(probes), 64):
            chunk = probes[i:i + 64]
            x = torch.stack([EVAL_TF(Image.open(p).convert('RGB')) for p, _ in chunk]).to(dev)
            top = model(x).topk(a.ntic, dim=1).indices.cpu()
            for (p, c), t in zip(chunk, top):
                stem = os.path.splitext(os.path.basename(p))[0]
                key = f'{c}__{stem}'
                ids = t.tolist()
                targets[key] = (sums[ids].sum(0) / cnt[ids].sum()).float()
                meta[key] = [c, stem, [ds.classes[j] for j in ids]]
                d = os.path.join(a.out, 'src', key)
                os.makedirs(d, exist_ok=True)
                lk = os.path.join(d, os.path.basename(p))
                if not os.path.lexists(lk):
                    os.symlink(os.path.abspath(p), lk)
            print(f'  probes: {min(i + 64, len(probes))}/{len(probes)}', flush=True)
    torch.save(targets, os.path.join(a.out, 'targets.pth'))
    json.dump(meta, open(os.path.join(a.out, 'probes.json'), 'w'))
    print(f'saved {len(targets)} per-probe targets; attacker classes K={K}')


if __name__ == '__main__':
    main()
