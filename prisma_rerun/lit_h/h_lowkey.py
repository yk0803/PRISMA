"""H: LowKey diagnostics (read-only on existing results; new outputs in runs/lit_checks/H).
Modes
  list    : 200 training images with a face (LowKey no-face copies excluded), the first 20 as a symlink tree for step 3,
            and 40 identities x 2 clean images for the preprocessing check.
  cos     : step 1. IR-50 (and the other two ensemble members) cosine between each original and its protected image on
            the aligned 112x112 crop LowKey optimises (landmarks and transform from the ORIGINAL, as in lowkey_protect.py).
            Two feeds: (a) exactly as LowKey's own pipeline feeds the models (get_ensemble with warp=True; captured with
            hooks), (b) the standard preprocessing of each model applied to a cv2 warp of the same crop.
  prep    : step 2. Per model: input size, channel order and normalisation actually fed by LowKey (regression of the
            captured input on an independently warped crop), the standard preprocessing (ONNX graph inspected for an
            embedded Sub/Mul), and genuine-vs-impostor AUC on clean faces under both feeds. Relevant source lines of the
            LowKey supplementary code are copied verbatim.
  loss    : step 2. Runs LowKey's Attack exactly as lowkey_protect.py on 5 images and records, per iteration, the total
            loss passed to backward() and the raw LPIPS value; reports the final values and the Attack source lines.
  summary : writes H/SUMMARY.txt."""
import argparse, glob, inspect, io, json, os, re, sys, time, types, contextlib
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('mode'); ap.add_argument('--supp'); ap.add_argument('--models'); ap.add_argument('--data'); ap.add_argument('--runs')
ap.add_argument('--out', required=True); ap.add_argument('--list'); ap.add_argument('--device', default='cuda:0'); ap.add_argument('sets', nargs='*')
a = ap.parse_args()
OUT = os.path.abspath(a.out); os.makedirs(OUT, exist_ok=True)
def jdump(o, f):
    json.dump(o, open(f + '.tmp', 'w'), indent=1, default=float); os.replace(f + '.tmp', f)
def stem(f): return os.path.splitext(f)[0]

# ------------------------------------------------------------------ list (no torch)
if a.mode == 'list':
    D, R = os.path.abspath(a.data), os.path.abspath(a.runs)
    nf = set()
    for f in glob.glob(f'{R}/prot_lowkey/train/_lowkey_no_face_s*.txt'): nf |= {l.strip() for l in open(f) if l.strip()}
    allf = sorted((c, f) for c in sorted(os.listdir(f'{D}/train')) if os.path.isdir(f'{D}/train/{c}')
                  for f in sorted(os.listdir(f'{D}/train/{c}')) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    ok = [(c, f) for c, f in allf if f'{c}/{f}' not in nf and os.path.isfile(f'{R}/prot_lowkey/train/{c}/{stem(f)}.png')
          and os.path.isfile(f'{R}/prot_hvsm/train/{c}/{stem(f)}.png') and glob.glob(f'{R}/prot_fawkes_mid/train/{c}/{stem(f)}*')]
    pick = ok[::max(1, len(ok) // 200)][:200]
    open(f'{OUT}/list200.txt', 'w').write(''.join(f'{c}/{f}\n' for c, f in pick))
    open(f'{OUT}/list20.txt', 'w').write(''.join(f'{c}/{f}\n' for c, f in pick[:20]))
    for c, f in pick[:20]:
        os.makedirs(f'{OUT}/sub20/{c}', exist_ok=True)
        if not os.path.lexists(f'{OUT}/sub20/{c}/{f}'): os.symlink(f'{D}/train/{c}/{f}', f'{OUT}/sub20/{c}/{f}')
    byc = {}
    for c, f in ok: byc.setdefault(c, []).append(f)
    pairs = [(c, fs[0], fs[-1]) for c, fs in sorted(byc.items()) if len(fs) >= 2][:40]
    open(f'{OUT}/pairs40.txt', 'w').write(''.join(f'{c}/{x}\n{c}/{y}\n' for c, x, y in pairs))
    print(f'list: {len(allf)} train images, {len(nf)} LowKey no-face, {len(ok)} usable -> 200 / 20 / {2 * len(pairs)} (40 ids x 2)')
    sys.exit(0)

# ------------------------------------------------------------------ summary (no torch)
if a.mode == 'summary':
    L = []
    def P(s=''): L.append(s); print(s, flush=True)
    J = lambda n: json.load(open(f'{OUT}/{n}')) if os.path.isfile(f'{OUT}/{n}') else None
    st = lambda v: f'mean {np.mean(v):.3f}  median {np.median(v):.3f}  min {np.min(v):.3f}' if v else 'n/a'
    P('H. LowKey diagnostics (runs/lit_checks/H). Cosine = similarity between original and protected image embeddings on the')
    P('aligned 112x112 crop LowKey optimises (transform from the original). (a) = fed exactly as LowKey feeds the model; (b) = standard preprocessing.')
    for f, title in (('cos_200.json', '1. 200 training images'), ('cos_20.json', '3. 20 images, LowKey re-run with LPIPS weight 0 (c_sim = 0)')):
        j = J(f); P(f'\n{title}')
        if not j: P('   not available'); continue
        P(f"   images used per set: {j['n']}")
        for s, v in j['sets'].items():
            for mk, mv in v.items():
                P(f'   {s:14s} {mk:10s} (a) {st(mv["lowkey_feed"])}   (b) {st(mv["standard_feed"])}')
    j = J('prep.json'); P('\n2. Preprocessing per ensemble model (input LowKey feeds vs the model\'s standard preprocessing)')
    if j:
        for mk, v in j['models'].items():
            P(f"   {mk}: input {v['input_shape']}, channel order {v['channel_order']} (R^2 {v['r2']}), fitted mean {v['fit_mean']} std {v['fit_std']} (in [0,1] units)")
            P(f"      standard: {v['standard']}   match: {v['match']}")
            P(f"      clean-face genuine vs impostor AUC: as fed by LowKey {v['auc_lowkey_feed']:.3f}, standard {v['auc_standard']:.3f} ({v['n_pairs']})")
        P('   source lines (verbatim):'); [P('      ' + l) for l in j['source']]
    j = J('loss5.json'); P('\n2b. Loss terms on 5 images (LowKey Attack as in lowkey_protect.py)')
    if j:
        P(f"   c_sim (LPIPS weight) {j['c_sim']}; sign of the LPIPS term in the loss: {j['lpips_sign']}  (from: {j['lpips_line']})")
        for r in j['images']:
            P(f"   {r['image']}: iterations {r['iters']}; final total loss {r['total_last']:.5f}; LPIPS raw {r['lpips_last']:.5f} "
              f"(x c_sim = {r['lpips_weighted_last']:.5f}); feature term {r['feature_last']:.5f}; first total {r['total_first']:.5f}")
            P(f"      final cosine original vs attacked (as fed): " + ', '.join(f'{k} {x:.3f}' for k, x in r['cos_final'].items()))
        P('   Attack.execute (verbatim, loss lines):'); [P('      ' + l) for l in j['execute_lines']]
    open(f'{OUT}/SUMMARY.txt', 'w').write('\n'.join(L) + '\n'); print(f'-> {OUT}/SUMMARY.txt'); sys.exit(0)

# ------------------------------------------------------------------ LowKey setup (identical to lowkey_protect.py)
SUPP, MOD, D, R = os.path.abspath(a.supp), os.path.abspath(a.models), os.path.abspath(a.data), os.path.abspath(a.runs)
_np_load = np.load
def _load(f, *k, **kw):
    kw.setdefault('allow_pickle', True)
    if isinstance(f, str) and not os.path.exists(f):
        alt = os.path.join(SUPP, 'align', os.path.basename(f))
        if os.path.exists(alt): f = alt
    return _np_load(f, *k, **kw)
np.load = _load
import torch, torch.nn as nn, torch.nn.functional as F
if __import__('os').environ.get('LK_AC', '0') == '1':
    import torch.nn.functional as _F
    _ag, _gs = _F.affine_grid, _F.grid_sample
    _F.affine_grid = lambda theta, size, align_corners=True: _ag(theta, size, align_corners=align_corners)
    _F.grid_sample = lambda inp, grid, mode='bilinear', padding_mode='zeros', align_corners=True: _gs(inp, grid, mode=mode, padding_mode=padding_mode, align_corners=align_corners)
    print('== align_corners=True in affine_grid/grid_sample (LowKey was written for torch < 1.3)', flush=True)
import lpips as _lpips
LPREC = []
class _LPIPS(nn.Module):
    _net = None
    def __init__(self, net_type='alex', version='0.1'):
        super().__init__()
        if _LPIPS._net is None:
            with contextlib.redirect_stdout(io.StringIO()):
                _LPIPS._net = _lpips.LPIPS(net=net_type, version=version, verbose=False)
        self.m = _LPIPS._net
    def forward(self, x, y):
        v = self.m(x, y).sum(0, keepdim=True); LPREC.append(float(v.detach().sum())); return v
_m = types.ModuleType('lpips_pytorch'); _m.LPIPS, _m.lpips = _LPIPS, None; sys.modules['lpips_pytorch'] = _m
os.chdir(SUPP); sys.path.insert(0, SUPP); sys.path.append(os.path.join(SUPP, 'align'))
import torchvision.transforms as transforms
from PIL import Image
import cv2
from util.feature_extraction_utils import normalize_transforms
from util.attack_utils import Attack
from util.prepare_utils import get_ensemble, prepare_dir_vec
from align.detector import detect_faces
from align.align_trans import get_reference_facial_points, warp_and_crop_face
from backbone.model_irse import IR_50
import onnx
from onnx2torch import convert
dev = torch.device(a.device); torch.cuda.set_device(dev) if dev.type == 'cuda' else None
to_tensor = transforms.ToTensor()
reference = get_reference_facial_points(default_square=True)
NAMES = ['ir50_evolve', 'r50_w600k', 'r100_glint']
ONNX = {'r50_w600k': f'{MOD}/buffalo_l/w600k_r50.onnx', 'r100_glint': f'{MOD}/antelopev2/antelopev2/glintr100.onnx'}
m1 = IR_50([112, 112]); m1.load_state_dict(torch.load(f'{MOD}/evolve_ir50/backbone_ir50_ms1m_epoch120.pth', map_location='cpu'))
MODELS = [m1, convert(onnx.load(ONNX['r50_w600k'])), convert(onnx.load(ONNX['r100_glint']))]
for m in MODELS:
    m.to(dev).eval()
    for p in m.parameters(): p.requires_grad_(False)
def onnx_norm(path):
    g = onnx.load(path).graph; inp = g.input[0].name; first = [n.op_type for n in g.node if inp in n.input]
    return first
STD = {'ir50_evolve': dict(order='RGB', mean=0.5, std=0.5, note='face.evoLVe: RGB, (x/255 - 0.5)/0.5')}
for k, p in ONNX.items():
    first = onnx_norm(p)
    emb = any(t in ('Sub', 'Mul', 'Div', 'Add') for t in first)
    STD[k] = dict(order='RGB', mean=0.0 if emb else 0.5, std=1 / 255 if emb else 0.5, embedded=emb, first_ops=first,
                  note=('InsightFace: normalisation inside the ONNX graph (first op %s) -> raw RGB 0..255' % first) if emb
                  else 'InsightFace: RGB, (x - 127.5)/127.5 = (x/255 - 0.5)/0.5')
CAP = {}
for k, m in zip(NAMES, MODELS):
    m.register_forward_pre_hook(lambda mod, inp, k=k: (CAP.setdefault(k, {}).setdefault('in', inp[0].detach()), None)[1])
    m.register_forward_hook(lambda mod, inp, out, k=k: CAP.setdefault(k, {}).__setitem__('out', (out[0] if isinstance(out, (tuple, list)) else out).detach().float().flatten(1)))

def landmarks_tfm(img):
    with torch.no_grad(): _, lm = detect_faces(img)
    if len(lm) == 0: return None
    pts = [[lm[0][j], lm[0][j + 5]] for j in range(5)]
    r = warp_and_crop_face(np.array(img), pts, reference, crop_size=(112, 112))
    return (r[1] if isinstance(r, tuple) else None), pts
def run_ext(ext, x):
    if isinstance(ext, nn.Module): return ext(x)
    if isinstance(ext, (list, tuple)): return [e(x) for e in ext]
    return prepare_dir_vec(ext, x, 512, False)
@torch.no_grad()
def lowkey_feed(img, theta):
    CAP.clear(); ext = get_ensemble(models=MODELS, sigma_gf=None, kernel_size_gf=None, combination=False, V_reduction=None, warp=True, theta_warp=theta)
    run_ext(ext, to_tensor(img).unsqueeze(0).to(dev))
    miss = [k for k in NAMES if 'out' not in CAP.get(k, {})]
    if miss and not getattr(lowkey_feed, '_warned', False):
        lowkey_feed._warned = True
        print(f'!! lowkey_feed: hooks did not fire for {miss}; captured {sorted(CAP)}; ext type {type(ext).__name__}'
              + (f' len {len(ext)} elems {[type(e).__name__ for e in ext]}' if isinstance(ext, (list, tuple)) else ''), flush=True)
    g = lambda k, t: CAP[k][t][0].cpu() if t in CAP.get(k, {}) else None
    return {k: g(k, 'out') for k in NAMES}, {k: g(k, 'in') for k in NAMES}
def crop(img, tfm):
    return cv2.warpAffine(np.asarray(img), tfm, (112, 112))
@torch.no_grad()
def standard_feed(cr):
    x01 = torch.from_numpy(cr).float().permute(2, 0, 1)[None] / 255; o = {}
    for k, m in zip(NAMES, MODELS):
        s = STD[k]; x = (x01 - s['mean']) / s['std']
        if s['order'] == 'BGR': x = x.flip(1)
        o[k] = m(x.contiguous().to(dev)); o[k] = (o[k][0] if isinstance(o[k], (tuple, list)) else o[k]).float().flatten(1)[0].cpu()
    return o
cos = lambda u, v: float(F.cosine_similarity(u[None], v[None])[0])
def find(d, c, f):
    g = sorted(glob.glob(f'{d}/{c}/{stem(f)}.png')) or sorted(glob.glob(f'{d}/{c}/{stem(f)}*'))
    return g[0] if g else None
items = [l.strip().split('/', 1) for l in open(a.list) if l.strip()] if a.list else []

# ------------------------------------------------------------------ cos
if a.mode == 'cos':
    sets = [(s.split('=', 1)[0], s.split('=', 1)[1]) for s in a.sets]
    res = {n: {k: dict(lowkey_feed=[], standard_feed=[]) for k in NAMES} for n, _ in sets}; used = 0; resized = {}; t0 = last = time.time()
    for i, (c, f) in enumerate(items, 1):
        img = Image.open(f'{D}/train/{c}/{f}').convert('RGB'); w, h = img.size
        lt = landmarks_tfm(img)
        if lt is None or lt[0] is None: continue
        tfm = lt[0]; theta = normalize_transforms(tfm, w, h); used += 1
        eo, _ = lowkey_feed(img, theta); so = standard_feed(crop(img, tfm))
        for n, d in sets:
            p = find(d, c, f)
            if p is None: continue
            z = Image.open(p).convert('RGB')
            if z.size != img.size: resized[n] = resized.get(n, 0) + 1; z = z.resize(img.size, Image.BICUBIC)
            ez, _ = lowkey_feed(z, theta); sz = standard_feed(crop(z, tfm))
            for k in NAMES:
                res[n][k]['lowkey_feed'].append(cos(eo[k], ez[k]) if eo[k] is not None and ez[k] is not None else float('nan')); res[n][k]['standard_feed'].append(cos(so[k], sz[k]))
        if time.time() - last > 15 or i == len(items):
            last = time.time(); el = last - t0
            print(f'  [cos] {i}/{len(items)}  used {used}  ' + '  '.join(f"{n} ir50 {np.mean(res[n]['ir50_evolve']['standard_feed']):.3f}" for n, _ in sets if res[n]['ir50_evolve']['standard_feed'])
                  + f'  eta {el / i * (len(items) - i) / 60:.1f} min', flush=True)
    jdump(dict(n=used, resized=resized, sets=res), f'{OUT}/{os.path.basename(a.list).replace("list", "cos_").replace(".txt", ".json")}')
    print('COS DONE')

# ------------------------------------------------------------------ prep
if a.mode == 'prep':
    fits = {k: [] for k in NAMES}; shapes = {}; embL = {k: [] for k in NAMES}; embS = {k: [] for k in NAMES}; ids = []; t0 = last = time.time()
    for i, (c, f) in enumerate(items, 1):
        img = Image.open(f'{D}/train/{c}/{f}').convert('RGB'); w, h = img.size; lt = landmarks_tfm(img)
        if lt is None or lt[0] is None: continue
        tfm = lt[0]; theta = normalize_transforms(tfm, w, h); cr = crop(img, tfm)
        eo, ins = lowkey_feed(img, theta); so = standard_feed(cr); ids.append(c)
        ref = torch.from_numpy(cr).float().permute(2, 0, 1) / 255
        for k in NAMES:
            embL[k].append(eo[k]); embS[k].append(so[k]); x = ins[k]; shapes[k] = list(x.shape)
            if x.shape[-2:] != ref.shape[-2:]: rr = F.interpolate(ref[None], size=x.shape[-2:], mode='bilinear', align_corners=False)[0]
            else: rr = ref
            row = []
            for ch in range(x.shape[0]):
                best = None
                for cc in range(3):
                    A = np.stack([rr[cc].flatten().numpy(), np.ones(rr[cc].numel())], 1); y = x[ch].flatten().numpy()
                    coef, *_ = np.linalg.lstsq(A, y, rcond=None); pred = A @ coef; r2 = 1 - ((y - pred) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-12)
                    if best is None or r2 > best[0]: best = (r2, cc, coef[0], coef[1])
                row.append(best)
            fits[k].append(row)
        if time.time() - last > 15 or i == len(items):
            last = time.time(); print(f'  [prep] {i}/{len(items)}  eta {(last - t0) / i * (len(items) - i) / 60:.1f} min', flush=True)
    def auc(E):
        E = F.normalize(torch.stack(E), dim=1); S = (E @ E.T).numpy(); n = len(ids); g, im = [], []
        for x in range(n):
            for y in range(x + 1, n): (g if ids[x] == ids[y] else im).append(S[x, y])
        g, im = np.array(g), np.array(im); allv = np.concatenate([g, im]); rk = allv.argsort().argsort() + 1
        return float((rk[:len(g)].sum() - len(g) * (len(g) + 1) / 2) / (len(g) * len(im))), f'{len(g)} genuine / {len(im)} impostor pairs'
    out = dict(models={}, source=[])
    for k in NAMES:
        fr = np.array([[r[1] for r in row] for row in fits[k]]); r2 = np.array([[r[0] for r in row] for row in fits[k]])
        sl = np.array([[r[2] for r in row] for row in fits[k]]); ic = np.array([[r[3] for r in row] for row in fits[k]])
        order = ''.join('RGB'[int(np.bincount(fr[:, ch]).argmax())] for ch in range(fr.shape[1]))
        std = 1 / np.median(sl, 0); mean = -np.median(ic, 0) / np.median(sl, 0)
        s = STD[k]; m_ok = order == s['order'] and np.allclose(mean, s['mean'], atol=0.05) and np.allclose(std, s['std'], rtol=0.1)
        aL, npairs = auc(embL[k]); aS, _ = auc(embS[k])
        out['models'][k] = dict(input_shape=shapes[k], channel_order=order, r2=[round(float(x), 3) for x in np.median(r2, 0)],
                                fit_mean=[round(float(x), 3) for x in mean], fit_std=[round(float(x), 4) for x in std],
                                standard=s['note'] + (f" (graph input ops {s.get('first_ops')})" if 'first_ops' in s else ''),
                                match=bool(m_ok), auc_lowkey_feed=aL, auc_standard=aS, n_pairs=npairs)
    for fn in ('util/prepare_utils.py', 'util/feature_extraction_utils.py', 'util/attack_utils.py'):
        try: src = open(os.path.join(SUPP, fn)).read().splitlines()
        except Exception as e: out['source'].append(f'{fn}: {e!r}'); continue
        for i, l in enumerate(src, 1):
            if re.search(r'[Nn]ormaliz|mean|std|interpolate|resize|112|flip|\[:, ?\[2, ?1, ?0\]|BGR|RGB|warp_image|grid_sample|affine_grid', l):
                out['source'].append(f'{fn}:{i}: {l.rstrip()}')
    jdump(out, f'{OUT}/prep.json'); print(json.dumps(out['models'], indent=1)); print('PREP DONE')

# ------------------------------------------------------------------ loss
if a.mode == 'loss':
    eps, n_iters, lr, c_sim = 0.05, 50, 0.0025, 0.05
    src = inspect.getsource(Attack.execute).splitlines()
    lines = [l.rstrip() for l in src if re.search(r'loss|lpips|c_sim|backward|sign|clamp', l)]
    lp = [l for l in src if re.search(r'lpips|c_sim', l) and re.search(r'loss', l)]
    sign = 'unknown'
    for l in lp:
        if re.search(r'loss\s*-=|-\s*self\.c_sim|-\s*tv_out|-\s*lpips', l): sign = 'subtracted (-)'
        elif re.search(r'loss\s*\+=|\+\s*self\.c_sim|\+\s*tv_out|\+\s*lpips', l): sign = 'added (+)'
    TOT = []; _gr = torch.autograd.grad
    def gr(outputs, inputs, *k, **kw):
        o = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        if o.numel() == 1: TOT.append(float(o.detach()))
        return _gr(outputs, inputs, *k, **kw)
    res = []
    for i, (c, f) in enumerate(items[:5], 1):
        img = Image.open(f'{D}/train/{c}/{f}').convert('RGB'); w, h = img.size; lt = landmarks_tfm(img)
        if lt is None or lt[0] is None: continue
        theta = normalize_transforms(lt[0], w, h); x = to_tensor(img).unsqueeze(0).to(dev); torch.manual_seed(42)
        ext = get_ensemble(models=MODELS, sigma_gf=None, kernel_size_gf=None, combination=False, V_reduction=None, warp=True, theta_warp=theta)
        dv = prepare_dir_vec(ext, x, 512, True)
        att = Attack(MODELS, 512, 'lpips', eps, c_sim, 'alex', lr, n_iters, 0.005, 1, None, 3, 7, True, warp=True, theta_warp=theta, V_reduction=None)
        TOT.clear(); LPREC.clear(); torch.autograd.grad = gr
        try: adv = att.execute(x, dv, 1).detach()
        finally: torch.autograd.grad = _gr
        eo, _ = lowkey_feed(img, theta); ea, _ = lowkey_feed(transforms.ToPILImage()(adv[0].cpu()), theta)
        s = -1 if sign.startswith('subtracted') else 1
        lpo = (LPREC[-2] + LPREC[-1]) / 2 if len(LPREC) >= 2 else float('nan'); lpw = c_sim * lpo
        res.append(dict(image=f'{c}/{f}', iters=len(TOT), total_first=TOT[0] if TOT else float('nan'), total_last=TOT[-1] if TOT else float('nan'),
                        lpips_last=lpo, lpips_weighted_last=lpw,
                        feature_last=(TOT[-1] - s * lpw) if TOT else float('nan'), lpips_calls=len(LPREC),
                        cos_final={k: cos(eo[k], ea[k]) for k in NAMES}))
        print(f'  [loss] {i}/5  iters {len(TOT)}  total {res[-1]["total_last"]:.5f}  lpips {res[-1]["lpips_last"]:.5f}  cos ir50 {res[-1]["cos_final"]["ir50_evolve"]:.3f}', flush=True)
    jdump(dict(c_sim=c_sim, lpips_sign=sign, lpips_line=' | '.join(l.strip() for l in lp), execute_lines=lines, images=res), f'{OUT}/loss5.json'); print('LOSS DONE')
