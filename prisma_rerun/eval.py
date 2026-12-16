"""Evaluate an already-trained victim on one or more probe directories (no training).

Used for the reverse attack (evaluate a victim on reverse-protected probes) and for re-scoring
saved victims on new probe sets.

  python eval.py --model runs/victim_corrected/model.pt --classes runs/surrogate/model.pt \
      --arch convnext_base --probe reverse=OUT/reverse_test --subset minors.txt --out runs/x/eval.json
"""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from common import build_model, image_folder


def evaluate(model, loader, device, subset_idx=None):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            if subset_idx is not None:
                keep = torch.isin(y, subset_idx)
                correct += (pred[keep] == y[keep]).sum().item()
                total += keep.sum().item()
            else:
                correct += (pred == y).sum().item()
                total += y.numel()
    return (100.0 * correct / total if total else float('nan')), total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--ref', required=True, help='a dataset dir with the SAME class list the victim was trained on')
    ap.add_argument('--arch', default='convnext_base')
    ap.add_argument('--probe', action='append', default=[], help='name=dir')
    ap.add_argument('--subset', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()

    dev = torch.device(a.device)
    ref = image_folder(a.ref)
    model = build_model(a.arch, len(ref.classes), pretrained=False)
    model.load_state_dict(torch.load(a.model, map_location='cpu'))
    model.to(dev)

    subset_idx = None
    if a.subset:
        names = [l.strip() for l in open(a.subset) if l.strip()]
        subset_idx = torch.tensor([ref.class_to_idx[n] for n in names], device=dev)

    res = {'model': a.model, 'arch': a.arch}
    for p in a.probe:
        name, d = p.split('=', 1)
        ds = image_folder(d)
        assert ds.classes == ref.classes, f'{name}: class list differs from ref'
        dl = DataLoader(ds, batch_size=64, num_workers=8, pin_memory=True)
        res[f'{name}_acc'], res[f'{name}_n'] = evaluate(model, dl, dev)
        if subset_idx is not None:
            res[f'{name}_acc_subset'], res[f'{name}_n_subset'] = evaluate(model, dl, dev, subset_idx)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(res)


if __name__ == '__main__':
    main()
