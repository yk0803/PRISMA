"""PRISMA Stage 1: target feature vectors, as in Target Vectors.ipynb (the version used for the paper).

For every training image the surrogate classifies correctly, its most probable incorrect classes
(top NTIC) receive one vote each. The NTIC classes with the most votes become the identity's target
classes, and the target vector is the mean pooled feature of all training images of those classes.
NTIC=1 reproduces Target Vectors.ipynb.

Fixes relative to the notebook (method unchanged):
  * class order taken from ImageFolder (sorted), not os.listdir;
  * misclassified images are skipped instead of voting for class index 0.
"""
import argparse
import json
from collections import Counter, defaultdict

import torch
from torch.utils.data import DataLoader

from common import build_model, gap_features, image_folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True, help='surrogate ConvNeXt state_dict (train_fr.py output)')
    ap.add_argument('--train', required=True)
    ap.add_argument('--ntic', type=int, default=1)
    ap.add_argument('--out', required=True, help='output .pth')
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()

    dev = torch.device(a.device)
    ds = image_folder(a.train)
    names = ds.classes
    model = build_model('convnext_base', len(names), pretrained=False)
    model.load_state_dict(torch.load(a.model, map_location='cpu'))
    model.to(dev).eval()

    feats = defaultdict(list)
    votes = defaultdict(Counter)
    votes_any = defaultdict(Counter)  # fallback only: top non-true classes of every image
    n_correct = n = 0
    with torch.no_grad():
        for x, y in DataLoader(ds, batch_size=64, shuffle=False, num_workers=8):
            x, y = x.to(dev), y.to(dev)
            f = gap_features(model, x)
            prob = model(x).softmax(1)
            top = prob.topk(a.ntic + 1, dim=1).indices
            for i in range(len(y)):
                t = y[i].item()
                feats[t].append(f[i].cpu())
                n += 1
                for c in [c for c in top[i].tolist() if c != t][:a.ntic]:
                    votes_any[t][c] += 1
                if top[i, 0].item() != t:
                    continue
                n_correct += 1
                for c in top[i, 1:].tolist():
                    votes[t][c] += 1

    targets, chosen = {}, {}
    for t in range(len(names)):
        if votes[t]:
            tc = [c for c, _ in votes[t].most_common(a.ntic)]
        else:  # no correctly classified training image (should not happen with a converged surrogate)
            tc = [c for c, _ in votes_any[t].most_common(a.ntic)]
            print(f'warning: {names[t]} has no correctly classified image; using fallback vote')
        pool = [v for c in tc for v in feats[c]]
        targets[names[t]] = torch.stack(pool).mean(0)
        chosen[names[t]] = [names[c] for c in tc]

    torch.save(targets, a.out)
    json.dump({'ntic': a.ntic, 'train_acc': 100 * n_correct / n, 'target_classes': chosen},
              open(a.out.replace('.pth', '.json'), 'w'), indent=1)
    print(f'saved {len(targets)} target vectors; surrogate train acc {100 * n_correct / n:.2f}%')


if __name__ == '__main__':
    main()
