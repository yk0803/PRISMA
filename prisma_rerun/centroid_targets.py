"""Reverse-attack variant (R3): per-class centroid targets in the ATTACKER's model.

For each identity, the target is the mean pooled (GAP) feature of that identity's own protected
training images, computed with the attacker's ConvNeXt. Same feature function and output format as
targets.py ({class name: 1024-d tensor}), so protect.py can use it unchanged.
"""
import argparse
import json
from collections import defaultdict

import torch
from torch.utils.data import DataLoader

from common import build_model, gap_features, image_folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help="attacker ConvNeXt state_dict (train_fr.py output)")
    ap.add_argument('--train', required=True, help="scraped protected training images (ImageFolder)")
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()

    dev = torch.device(a.device)
    ds = image_folder(a.train)
    names = ds.classes
    model = build_model('convnext_base', len(names), pretrained=False)
    model.load_state_dict(torch.load(a.model, map_location='cpu'))
    model.to(dev).eval()

    sums, counts = {}, defaultdict(int)
    with torch.no_grad():
        for x, y in DataLoader(ds, batch_size=64, shuffle=False, num_workers=8):
            f = gap_features(model, x.to(dev)).float().cpu()
            for i, t in enumerate(y.tolist()):
                sums[t] = f[i] if t not in sums else sums[t] + f[i]
                counts[t] += 1

    missing = [names[t] for t in range(len(names)) if t not in sums]
    if missing:
        raise SystemExit(f'no training images for {len(missing)} classes, e.g. {missing[:3]}')
    targets = {names[t]: sums[t] / counts[t] for t in range(len(names))}
    torch.save(targets, a.out)
    json.dump({'kind': 'own-class centroid', 'n_per_class': {names[t]: counts[t] for t in range(len(names))}},
              open(a.out.replace('.pth', '.json'), 'w'), indent=1)
    print(f'saved {len(targets)} centroid targets from {sum(counts.values())} images')


if __name__ == '__main__':
    main()
