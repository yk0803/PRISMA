"""Compute the remaining exact table numbers from artifacts already on disk (inference only, no training):
 - 'Protected' = accuracy on the protected TRAINING images (the paper's column definition), overall and
   on the minors subset, for the main table, the minors scenario, and each parameter-study config;
 - mean optimisation 'Steps' per config from the protect logs.
Run:  python finalize_numbers.py   (prints a JSON block to paste back)
"""
import csv
import glob
import json
import os

import torch
from torch.utils.data import DataLoader

from common import build_model, image_folder

RUNS = os.path.expanduser('~/PRISMA/runs')
DATA = os.path.expanduser('~/PRISMA/PRISMA_data')
_mf = os.path.expanduser('~/PRISMA/minors.txt')
MINORS = [l.strip() for l in open(_mf) if l.strip()] if os.path.exists(_mf) else []
DEV = os.environ.get('PRISMA_DEV', 'cuda:0')
ARCHES = ['convnext_base', 'resnet101', 'vgg16', 'efficientnet_b0', 'mobilenet_v3_large']


def acc_on(model_dir, data_dir, arch, img=224):
    """overall accuracy and minors-subset accuracy of <model_dir>/model.pt on <data_dir>."""
    mp = os.path.join(model_dir, 'model.pt')
    if not (os.path.exists(mp) and os.path.isdir(data_dir)):
        return None
    ds = image_folder(data_dir, img)
    m = build_model(arch, len(ds.classes), pretrained=False)
    m.load_state_dict(torch.load(mp, map_location='cpu'))
    m.to(DEV).eval()
    minor_idx = {ds.class_to_idx[c] for c in MINORS if c in ds.class_to_idx}
    corr = tot = mc = mt = 0
    with torch.no_grad():
        for x, y in DataLoader(ds, batch_size=64, num_workers=0, pin_memory=True):
            p = m(x.to(DEV)).argmax(1).cpu()
            for pi, yi in zip(p.tolist(), y.tolist()):
                tot += 1; corr += (pi == yi)
                if yi in minor_idx:
                    mt += 1; mc += (pi == yi)
    return {'overall': round(100 * corr / tot, 2),
            'minors': (round(100 * mc / mt, 2) if mt else None), 'n': tot}


def mean_steps(prot_dir):
    f = os.path.join(prot_dir, 'train', '_protect_log.csv')
    if not os.path.exists(f):
        return None
    s = [int(r['steps']) for r in csv.DictReader(open(f)) if r.get('steps')]
    return round(sum(s) / len(s), 0) if s else None


out = {'main_protected': {}, 'minors_protected': {}, 'param_protected': {}, 'steps': {}}

print('main table protected-train accuracy...', flush=True)
for a in ARCHES:
    out['main_protected'][a] = acc_on(f'{RUNS}/victim_corrected_{a}', f'{RUNS}/prot_corrected/train', a)

print('minors scenario protected accuracy (minors subset = protected minors)...', flush=True)
for a in ARCHES:
    r = acc_on(f'{RUNS}/victim_corrected_minors_{a}', f'{RUNS}/scenario/minors/train', a)
    out['minors_protected'][a] = r  # use the 'minors' field (protected minors), 'overall' is the mixed set

print('parameter study protected-train accuracy + steps...', flush=True)
out['param_protected']['recommended'] = acc_on(f'{RUNS}/victim_corrected', f'{RUNS}/prot_corrected/train', 'convnext_base')
out['steps']['recommended'] = mean_steps(f'{RUNS}/prot_corrected')
for cfg in ['a1', 'a4', 'e4', 'e12', 'ntic2', 'ntic5']:
    out['param_protected'][cfg] = acc_on(f'{RUNS}/victim_corrected_{cfg}', f'{RUNS}/prot_corrected_{cfg}/train', 'convnext_base')
    out['steps'][cfg] = mean_steps(f'{RUNS}/prot_corrected_{cfg}')

print(json.dumps(out, indent=1))
