"""LowKey protection, full resolution, driven by the OFFICIAL LowKey code (ICLR'21 supplementary:
attack_dir_warp.py + util/ + align/ + backbone/). The attack loop, alignment/warp, ensemble construction,
direction vector, LPIPS penalty and every hyper-parameter are taken unchanged from attack_dir_warp.py.

The only substitution is the face-recognition ensemble (prepare_models): the original checkpoints are not
available, so the ensemble is built from public ArcFace models of the same families:
  face.evoLVe IR-50 (ArcFace head, focal loss, MS-Celeb-1M; loaded into LowKey's own backbone.model_irse),
  InsightFace ResNet-50 (WebFace600K) and ResNet-100 (Glint360K), converted from ONNX with onnx2torch.

Two compatibility shims for current numpy / torchvision, neither changes the computation:
  * np.load(allow_pickle=True) for the MTCNN .npy weights (object arrays);
  * lpips_pytorch.LPIPS -> the reference `lpips` package (same LPIPS v0.1 AlexNet weights and layer
    averaging; summed over the batch as lpips_pytorch does). Batch size is 1 under warping anyway.

Resumable: an existing output PNG is skipped; outputs are written atomically.
  CUDA_VISIBLE_DEVICES=1 python lowkey_protect.py --src DATA/train --dst RUNS/prot_lowkey/train \
      --supp "LOWKEY/supp material" --models LOWKEY/models --shard 0 --nshards 2
"""
import argparse
import contextlib
import io
import os
import sys
import time
import types
import warnings

warnings.filterwarnings('ignore')
os.environ.setdefault('PYTHONWARNINGS', 'ignore')

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--src', required=True)
ap.add_argument('--dst', required=True)
ap.add_argument('--supp', required=True, help='folder holding attack_dir_warp.py, util/, align/, backbone/')
ap.add_argument('--models', required=True)
ap.add_argument('--shard', type=int, default=0)
ap.add_argument('--nshards', type=int, default=1)
ap.add_argument('--limit', type=int, default=0)
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--c_sim', type=float, default=0.05)   # official 0.05
ap.add_argument('--n_iters', type=int, default=50)     # official 50
a = ap.parse_args()
SUPP, MOD = os.path.abspath(a.supp), os.path.abspath(a.models)
SRC, DST = os.path.abspath(a.src), os.path.abspath(a.dst)
TEST = bool(os.environ.get('PRISMA_TEST'))  # local smoke test: random weights, no downloads

# --- shim 1: MTCNN weights are pickled object arrays; also resolve them relative to align/
_np_load = np.load


def _load(f, *k, **kw):
    kw.setdefault('allow_pickle', True)
    if isinstance(f, str) and not os.path.exists(f):
        alt = os.path.join(SUPP, 'align', os.path.basename(f))
        if os.path.exists(alt):
            f = alt
    return _np_load(f, *k, **kw)


np.load = _load

import torch
import torch.nn as nn
if __import__('os').environ.get('LK_AC', '1') == '1':
    import torch.nn.functional as _F
    _ag, _gs = _F.affine_grid, _F.grid_sample
    _F.affine_grid = lambda theta, size, align_corners=True: _ag(theta, size, align_corners=align_corners)
    _F.grid_sample = lambda inp, grid, mode='bilinear', padding_mode='zeros', align_corners=True: _gs(inp, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)
    print('== align_corners=True in affine_grid/grid_sample (LowKey was written for torch < 1.3)', flush=True)
import lpips as _lpips

torch.set_num_threads(a.threads)


# --- shim 2: lpips_pytorch -> lpips (one shared network, as LowKey builds a new Attack per image)
class _LPIPS(nn.Module):
    _net = None

    def __init__(self, net_type='alex', version='0.1'):
        super().__init__()
        if _LPIPS._net is None:
            with contextlib.redirect_stdout(io.StringIO()):
                _LPIPS._net = _lpips.LPIPS(net=net_type, version=version, verbose=False, pnet_rand=TEST)
        self.m = _LPIPS._net

    def forward(self, x, y):
        return self.m(x, y).sum(0, keepdim=True)


_m = types.ModuleType('lpips_pytorch')
_m.LPIPS, _m.lpips = _LPIPS, None
sys.modules['lpips_pytorch'] = _m

os.chdir(SUPP)
sys.path.insert(0, SUPP)
sys.path.append(os.path.join(SUPP, 'align'))  # some copies of the MTCNN code import box_utils/get_nets flat
import torchvision.transforms as transforms
from PIL import Image
from util.feature_extraction_utils import normalize_transforms
from util.attack_utils import Attack
from util.prepare_utils import get_ensemble, prepare_dir_vec
from align.detector import detect_faces
from align.align_trans import get_reference_facial_points, warp_and_crop_face
from backbone.model_irse import IR_50

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
to_tensor = transforms.ToTensor()

# --- hyper-parameters: verbatim from attack_dir_warp.py
eps = 0.05
n_iters = a.n_iters
input_size = [112, 112]
attack_type = 'lpips'
c_tv = None
c_sim = a.c_sim
lr = 0.0025
net_type = 'alex'
noise_size = 0.005
n_starts = 1
kernel_size_gf = 7
sigma_gf = 3
combination = True
direction = 1
crop_size = 112
scale = crop_size / 112.
dim = 512


# --- ensemble (replaces prepare_models)
def build_models():
    m1 = IR_50(input_size)
    if not TEST:
        m1.load_state_dict(torch.load(f'{MOD}/evolve_ir50/backbone_ir50_ms1m_epoch120.pth', map_location='cpu'))
        import onnx
        from onnx2torch import convert
        m2 = convert(onnx.load(f'{MOD}/buffalo_l/w600k_r50.onnx'))
        m3 = convert(onnx.load(f'{MOD}/antelopev2/antelopev2/glintr100.onnx'))
    else:
        m2, m3 = IR_50(input_size), IR_50(input_size)
    ms = []
    for m in (m1, m2, m3):
        m = m.to(device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        ms.append(m)
    return ms


models_attack = build_models()
reference = get_reference_facial_points(default_square=True) * scale

items = []
for c in sorted(os.listdir(SRC)):
    d = os.path.join(SRC, c)
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                items.append((c, f))
mine = [(i, c, f) for i, (c, f) in enumerate(items) if i % a.nshards == a.shard]
if a.limit:
    mine = mine[:a.limit]
todo = [(i, c, f) for i, c, f in mine
        if not os.path.exists(os.path.join(DST, c, os.path.splitext(f)[0] + '.png'))]
print(f'[lowkey s{a.shard}] {len(items)} images in {SRC}; this shard {len(mine)}, already done '
      f'{len(mine) - len(todo)}, to do {len(todo)} | device {device}', flush=True)

noface_log = os.path.join(DST, f'_lowkey_no_face_s{a.shard}.txt')
os.makedirs(DST, exist_ok=True)
t0, n_ok, n_nf = time.time(), 0, 0
for k, (gi, c, f) in enumerate(todo, 1):
    os.makedirs(os.path.join(DST, c), exist_ok=True)
    out = os.path.join(DST, c, os.path.splitext(f)[0] + '.png')
    tmp = out + '.tmp.png'
    img = Image.open(os.path.join(SRC, c, f)).convert('RGB')
    h, w, _ = np.array(img).shape
    try:
        with torch.no_grad():
            _, landmarks = detect_faces(img)
        if len(landmarks) == 0:
            raise ValueError('no face')
    except Exception:
        img.save(tmp)
        os.replace(tmp, out)  # no face found: the image stays unprotected, as it would for a user
        with open(noface_log, 'a') as fh:
            fh.write(f'{c}/{f}\n')
        n_nf += 1
        continue
    facial5points = [[landmarks[0][j], landmarks[0][j + 5]] for j in range(5)]
    _, tfm = warp_and_crop_face(np.array(img), facial5points, reference, crop_size=(crop_size, crop_size))
    theta = normalize_transforms(tfm, w, h)
    tensor_img = to_tensor(img).unsqueeze(0).to(device)
    torch.manual_seed(a.seed + gi)

    dir_vec_extractor = get_ensemble(models=models_attack, sigma_gf=None, kernel_size_gf=None, combination=False,
                                     V_reduction=None, warp=True, theta_warp=theta)
    dir_vec = prepare_dir_vec(dir_vec_extractor, tensor_img, dim, combination)
    attack = Attack(models_attack, dim, attack_type, eps, c_sim, net_type, lr,
                    n_iters, noise_size, n_starts, c_tv, sigma_gf, kernel_size_gf,
                    combination, warp=True, theta_warp=theta, V_reduction=None)
    img_attacked = attack.execute(tensor_img, dir_vec, direction).detach().cpu()
    transforms.ToPILImage()(img_attacked[0]).save(tmp)
    os.replace(tmp, out)
    n_ok += 1
    if k % 10 == 0 or k == len(todo):
        el = time.time() - t0
        print(f'[lowkey s{a.shard}] {k}/{len(todo)} | protected {n_ok} no-face {n_nf} | '
              f'{el / k:.1f} s/img, eta {el / k * (len(todo) - k) / 60:.0f} min', flush=True)
print(f'[lowkey s{a.shard}] DONE {n_ok} protected, {n_nf} no-face in {(time.time() - t0) / 60:.1f} min', flush=True)
