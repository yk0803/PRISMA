"""G: PRISMA Stage 1 with the CelebA-trained ConvNeXt (reverse-attack attacker, no MTF identities in its classes).
For every MTF training image, the attacker model's NTIC most probable CelebA identities get one vote (no true class to
exclude); per MTF identity the NTIC most voted CelebA identities are its target classes, and the target vector is the
mean pooled feature (same model) of all CelebA training images of those identities.
Usage: targets_celeba.py --model M --celeba-train CT --train MTF_TRAIN --out targets.pth [--ntic 2]"""
import argparse, json, os, sys, time
from collections import Counter, defaultdict
ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True); ap.add_argument('--celeba-train', required=True); ap.add_argument('--train', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--ntic', type=int, default=2); ap.add_argument('--device', default='cuda:0')
a = ap.parse_args()
import torch
from torch.utils.data import DataLoader
from common import build_model, gap_features, image_folder
dev = torch.device(a.device)
cds = image_folder(a.celeba_train); K = len(cds.classes)
m = build_model('convnext_base', K, pretrained=False); m.load_state_dict(torch.load(a.model, map_location='cpu')); m.to(dev).eval()
sums = torch.zeros(K, 1024, dtype=torch.float64); cnt = torch.zeros(K, dtype=torch.float64); n = 0; last = time.time()
with torch.no_grad():
    for x, y in DataLoader(cds, batch_size=64, num_workers=0):
        f = gap_features(m, x.to(dev)).double().cpu(); sums.index_add_(0, y, f); cnt.index_add_(0, y, torch.ones(len(y), dtype=torch.float64)); n += len(y)
        if time.time() - last > 15: last = time.time(); print(f'  CelebA class features {n}/{len(cds)}', flush=True)
mds = image_folder(a.train); votes = defaultdict(Counter); n = 0
with torch.no_grad():
    for x, y in DataLoader(mds, batch_size=64, num_workers=0):
        top = m(x.to(dev)).topk(a.ntic, dim=1).indices.cpu()
        for yi, t in zip(y.tolist(), top.tolist()):
            for c in t: votes[yi][c] += 1
        n += len(y); print(f'  MTF votes {n}/{len(mds)}', flush=True)
targets, chosen = {}, {}
for t, name in enumerate(mds.classes):
    tc = [c for c, _ in votes[t].most_common(a.ntic)]
    targets[name] = (sums[tc].sum(0) / cnt[tc].sum()).float(); chosen[name] = [cds.classes[c] for c in tc]
torch.save(targets, a.out + '.tmp'); os.replace(a.out + '.tmp', a.out)
json.dump({'ntic': a.ntic, 'celeba_classes': K, 'target_classes': chosen}, open(a.out.replace('.pth', '.json'), 'w'), indent=1)
print(f'TARGETS DONE: {len(targets)} MTF identities, {K} CelebA classes -> {a.out}')
