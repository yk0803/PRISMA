"""B4 sanity checks (read only). Writes one JSON.
 lowkey  : protected Lowkey training images vs originals (per-image MSE, L_inf, unchanged count).
 facenet : gallery/probe pairing for the frozen FaceNet evaluation (counts, classes, file names, sizes).
 direction: does PRISMA Stage 2 move images toward their target in the model that computed it?
            cosine(features, target) before vs after, with features exactly as protect.py computes them
            (corrected mode: Resize(224), no normalisation, gap_features, L2-normalised) and, for comparison,
            with common.EVAL_TF. Checked for (i) our surrogate on prot_hvsm and (ii) the CelebA attacker."""
import argparse, glob, inspect, json, os, random, sys
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('--code', required=True); ap.add_argument('--runs', required=True); ap.add_argument('--data', required=True)
ap.add_argument('--out', required=True); ap.add_argument('--device', default='cuda:0'); ap.add_argument('--n', type=int, default=256)
a = ap.parse_args()
sys.path.insert(0, a.code)
import torch, torch.nn.functional as F
from torchvision import transforms as T
from PIL import Image
import common
R, D = a.runs, a.data
OUT = {}

def stem(f): return os.path.splitext(f)[0]

# ---------------- Lowkey vs originals
def lowkey():
    pd = f'{R}/prot_lowkey/train'
    if not os.path.isdir(pd): return dict(error=f'missing {pd}')
    mse, linf, same, n, miss, sizes = [], [], 0, 0, 0, {}
    cl = sorted((c, f) for c in os.listdir(f'{D}/train') for f in os.listdir(f'{D}/train/{c}'))
    for i, (c, f) in enumerate(cl, 1):
        cand = [p for p in glob.glob(f'{pd}/{c}/{stem(f)}.*')]
        if not cand: miss += 1; continue
        x = np.asarray(Image.open(f'{D}/train/{c}/{f}').convert('RGB')).astype(np.int16)
        z = np.asarray(Image.open(cand[0]).convert('RGB')).astype(np.int16)
        if x.shape != z.shape: sizes[str(z.shape)] = sizes.get(str(z.shape), 0) + 1; continue
        d = (z - x); n += 1
        mse.append(float((d.astype(np.float64) ** 2).mean())); linf.append(int(np.abs(d).max())); same += int(not d.any())
        if i % 500 == 0: print(f'  [lowkey] {i}/{len(cl)}', flush=True)
    logs = []
    for f in glob.glob(f'{R}/logs/**/*lowkey*convnext*.log', recursive=True)[:5]:
        logs.append(dict(file=f, head=open(f, errors='ignore').read(600)))
    return dict(dir=pd, compared=n, missing=miss, size_mismatch=sizes, identical_images=same,
                mse_mean=float(np.mean(mse)) if mse else None, mse_p5=float(np.percentile(mse, 5)) if mse else None,
                linf_mean=float(np.mean(linf)) if linf else None, victim_logs=logs)

# ---------------- FaceNet pairing
def facenet():
    r = dict(json=[])
    for f in sorted(glob.glob(f'{R}/facenet/*.json')):
        try: j = json.load(open(f))
        except Exception as e: j = repr(e)
        r['json'].append(dict(file=f, content=j if len(json.dumps(j)) < 3000 else {k: j[k] for k in list(j)[:30]}))
    for name, gd in (('clean', f'{D}/train'), ('prisma', f'{R}/prot_hvsm/train'), ('lowkey', f'{R}/prot_lowkey/train'),
                     ('fawkes_mid', f'{R}/prot_fawkes_mid/train')):
        if not os.path.isdir(gd): r[name] = 'missing'; continue
        cls = sorted(c for c in os.listdir(gd) if os.path.isdir(f'{gd}/{c}'))
        files = [(c, f) for c in cls for f in os.listdir(f'{gd}/{c}') if not f.startswith('_')]
        sz = {}
        for c, f in random.Random(0).sample(files, min(200, len(files))):
            s = Image.open(f'{gd}/{c}/{f}').size; sz[str(s)] = sz.get(str(s), 0) + 1
        cleanst = {(c, stem(f)) for c in os.listdir(f'{D}/train') for f in os.listdir(f'{D}/train/{c}')}
        st = {(c, stem(f).replace('_cloaked', '').replace('_mid', '')) for c, f in files}
        r[name] = dict(classes=len(cls), images=len(files), sizes_sample=sz,
                       stems_matching_clean=len(st & cleanst), name_examples=[f for _, f in files[:3]])
    pc = sorted(os.listdir(f'{D}/test'))
    r['probe'] = dict(classes=len(pc), images=sum(len(os.listdir(f'{D}/test/{c}')) for c in pc))
    return r

# ---------------- direction toward target
def feats(enc, xs, mode):
    if mode == 'protect':
        x = torch.stack([T.Resize(224)(T.ToTensor()(im)) for im in xs]).to(a.device)
    else:
        x = torch.stack([common.EVAL_TF(im) for im in xs]).to(a.device)
    with torch.no_grad():
        return F.normalize(common.gap_features(enc, x).float(), dim=1)

def load_model(path):
    sd = torch.load(path, map_location='cpu')
    K = [v.shape[0] for k, v in sd.items() if v.dim() == 2][-1]
    enc = common.build_model('convnext_base', K, pretrained=False); enc.load_state_dict(sd)
    return enc.to(a.device).eval(), K

def direction(model, targets, pairs, tag):
    enc, K = load_model(model); tg = torch.load(targets, map_location='cpu')
    res = dict(model=model, classes=K, targets=targets, n=len(pairs))
    for mode in ('protect', 'eval_tf'):
        before, after = [], []
        for i in range(0, len(pairs), 16):
            ch = pairs[i:i + 16]
            t = F.normalize(torch.stack([tg[k].float() for k, _, _ in ch]), dim=1).to(a.device)
            fb = feats(enc, [Image.open(c).convert('RGB') for _, c, _ in ch], mode)
            fa = feats(enc, [Image.open(p).convert('RGB') for _, _, p in ch], mode)
            before += (fb * t).sum(1).tolist(); after += (fa * t).sum(1).tolist()
        b, aa = np.array(before), np.array(after)
        res[mode] = dict(cos_before=float(b.mean()), cos_after=float(aa.mean()), share_increased=float((aa > b).mean()))
        print(f'  [{tag}] {mode:8s} cos to target before {b.mean():.4f} after {aa.mean():.4f}  increased for {100*(aa > b).mean():.1f}%', flush=True)
    return res

def main_pairs():
    tg = torch.load(f'{R}/targets_ntic2.pth', map_location='cpu')
    cl = sorted((c, f) for c in os.listdir(f'{D}/train') for f in os.listdir(f'{D}/train/{c}'))
    random.Random(0).shuffle(cl)
    out = []
    for c, f in cl:
        p = f'{R}/prot_hvsm/train/{c}/{stem(f)}.png'
        if c in tg and os.path.isfile(p): out.append((c, f'{D}/train/{c}/{f}', p))
        if len(out) >= a.n: break
    return out

def celeba_pairs():
    W = f'{R}/reverse_celeba_hvsm'; tg = torch.load(f'{W}/targets.pth', map_location='cpu'); out = []
    for k in sorted(tg)[:a.n]:
        src = glob.glob(f'{W}/src/{k}/*'); p = glob.glob(f'{W}/prot/{k}/*.png')
        if src and p: out.append((k, src[0], p[0]))
    return out

for name, fn in (('lowkey', lowkey), ('facenet', facenet),
                 ('direction_surrogate', lambda: direction(f'{R}/surrogate/model.pt', f'{R}/targets_ntic2.pth', main_pairs(), 'surrogate')),
                 ('direction_celeba', lambda: direction(f'{R}/attacker_celeba/model.pt', f'{R}/reverse_celeba_hvsm/targets.pth', celeba_pairs(), 'celeba'))):
    print(f'== {name}', flush=True)
    try: OUT[name] = fn()
    except Exception as e:
        import traceback; traceback.print_exc(); OUT[name] = dict(error=repr(e))
OUT['eval_tf_repr'] = repr(getattr(common, 'EVAL_TF', None))
try: OUT['gap_features_source'] = inspect.getsource(common.gap_features)
except Exception as e: OUT['gap_features_source'] = repr(e)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(OUT, open(a.out, 'w'), indent=1, default=str)
print('SANITY DONE ->', a.out)
