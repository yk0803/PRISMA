"""Ablation for the augmentation component (what it is for: protection that survives an FR system's
preprocessing). No training: protected images are passed through common preprocessing changes and we
measure whether the surrogate still sees them at their PRISMA target, i.e. the cosine similarity
between the surrogate features of the transformed image and the image's class target.

Compared sets (name=dir): e.g. full PRISMA vs PRISMA without augmentation, plus the clean images as the
reference level. Higher cosine to the target = the perturbation still does its job after the change.

  python aug_robust.py --model runs/surrogate/model.pt --targets runs/targets_ntic2.pth \
      --set clean=PRISMA_data/train --set full=runs/prot_hvsm/train --set noaug=runs/prot_hvsm_noaug/train \
      --out runs/aug_robust_hvsm.json --device cuda:0
"""
import argparse
import io
import json
import os

import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torchvision.transforms import functional as TF

from common import EVAL_TF, build_model, gap_features, list_images


def jpeg(im, q=75):
    b = io.BytesIO(); im.save(b, 'JPEG', quality=q); b.seek(0)
    return Image.open(b).convert('RGB')


TRANSFORMS = {
    'none': lambda im: im,
    'hflip': TF.hflip,
    'downscale_x0.25': lambda im: im.resize((im.width // 4, im.height // 4), Image.BICUBIC),
    'brightness_1.2': lambda im: TF.adjust_brightness(im, 1.2),
    'contrast_0.8': lambda im: TF.adjust_contrast(im, 0.8),
    'rotate_5deg': lambda im: TF.rotate(im, 5),
    'jpeg_q75': jpeg,
    'blur_sigma1': lambda im: im.filter(ImageFilter.GaussianBlur(1)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--targets', required=True)
    ap.add_argument('--set', action='append', required=True, help='name=dir (ImageFolder; protected files are <class>/<stem>.png)')
    ap.add_argument('--limit', type=int, default=0, help='first N images per set (0 = all)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    dev = torch.device(a.device)

    targets = torch.load(a.targets, map_location='cpu')
    names = sorted(targets)
    model = build_model('convnext_base', len(names), pretrained=False)
    model.load_state_dict(torch.load(a.model, map_location='cpu'))
    model.to(dev).eval()

    res = {}
    for spec in a.set:
        name, root = spec.split('=', 1)
        items = list_images(root)
        if a.limit:
            items = items[:a.limit]
        res[name] = {}
        for tn, tf in TRANSFORMS.items():
            tot, n = 0.0, 0
            with torch.no_grad():
                for i in range(0, len(items), 32):
                    chunk = items[i:i + 32]
                    x = torch.stack([EVAL_TF(tf(Image.open(p).convert('RGB'))) for p, _ in chunk]).to(dev)
                    f = F.normalize(gap_features(model, x), dim=1)
                    t = F.normalize(torch.stack([targets[c] for _, c in chunk]).to(dev).float(), dim=1)
                    tot += (f * t).sum(1).sum().item(); n += len(chunk)
            res[name][tn] = tot / n
            print(f'  {name:8} {tn:16} cos to target {res[name][tn]:.4f}  ({n} images)', flush=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    print('*****  PRINT FOR ME  *****')
    print(f'{"transform":18}' + ''.join(f'{k:>10}' for k in res))
    for tn in TRANSFORMS:
        print(f'{tn:18}' + ''.join(f'{res[k][tn]:>10.4f}' for k in res))
    print('*****')


if __name__ == '__main__':
    main()
