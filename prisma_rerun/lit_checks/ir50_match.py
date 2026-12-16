"""A: frozen-matcher check with face.evoLVe IR-50 (the ArcFace model in our LowKey ensemble).
Gallery = training images of a set (protected or clean), template = mean L2-normalised embedding per identity;
queries = the 1,305 clean probes; prediction = nearest template (cosine). Same protocol as facenet_eval.py.
Faces are aligned as LowKey does (MTCNN 5 points -> warp_and_crop_face 112x112, default square reference); an
unaligned variant (whole image resized to 112) is also reported. Embedding = IR-50(x) + IR-50(flip x), L2-normalised.
Input normalisation (x-0.5)/0.5; channel order RGB or BGR is chosen on the CLEAN gallery and then fixed.
Embeddings are cached per set (resumable).
Usage: ir50_match.py --supp S --models M --data D --minors F --out OUT name=dir ...   (first set must be clean)"""
import argparse, json, os, sys, time
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('--supp', required=True); ap.add_argument('--models', required=True); ap.add_argument('--data', required=True)
ap.add_argument('--minors', required=True); ap.add_argument('--out', required=True); ap.add_argument('--device', default='cuda:0')
ap.add_argument('--workers', type=int, default=12); ap.add_argument('sets', nargs='+')
a = ap.parse_args()
SUPP = os.path.abspath(a.supp); OUT = os.path.abspath(a.out); D = os.path.abspath(a.data); os.makedirs(OUT, exist_ok=True)
sets = [(s.split('=', 1)[0], os.path.abspath(s.split('=', 1)[1])) for s in a.sets]
_np_load = np.load
def _load(f, *k, **kw):
    kw.setdefault('allow_pickle', True)
    if isinstance(f, str) and not os.path.exists(f):
        alt = os.path.join(SUPP, 'align', os.path.basename(f))
        if os.path.exists(alt): f = alt
    return _np_load(f, *k, **kw)
np.load = _load
os.chdir(SUPP); sys.path.insert(0, SUPP); sys.path.append(os.path.join(SUPP, 'align'))
import torch
from PIL import Image
from multiprocessing import get_context

def list_images(root):
    out = []
    for c in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
        for f in sorted(os.listdir(os.path.join(root, c))):
            if f.lower().endswith(('.jpg', '.jpeg', '.png')): out.append((os.path.join(root, c, f), c))
    return out

def init_worker():
    torch.set_num_threads(1)
    global detect_faces, warp, REF
    from align.detector import detect_faces
    from align.align_trans import get_reference_facial_points, warp_and_crop_face as warp
    REF = get_reference_facial_points(default_square=True)

def align(p):
    """-> (aligned 112x112 uint8 RGB, unaligned 112x112 uint8 RGB, face found)"""
    im = Image.open(p).convert('RGB'); arr = np.asarray(im)
    un = np.asarray(im.resize((112, 112), Image.BILINEAR))
    s = 512 / max(im.size); sm = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.BILINEAR) if s < 1 else im
    s = min(s, 1.0)
    try:
        with torch.no_grad(): boxes, lms = detect_faces(sm)
        if len(lms) == 0: raise ValueError
        k = int(np.argmax([(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]))
        pts = [[lms[k][j] / s, lms[k][j + 5] / s] for j in range(5)]
        r = warp(arr, pts, REF, crop_size=(112, 112)); f = r[0] if isinstance(r, tuple) else r
        return np.ascontiguousarray(f[:, :, :3]).astype(np.uint8), un, True, ''
    except Exception as e:
        return un, un, False, repr(e)[:200]

POOL = get_context('fork').Pool(a.workers, initializer=init_worker)   # forked before CUDA is initialised
from backbone.model_irse import IR_50
dev = torch.device(a.device)
net = IR_50([112, 112]); net.load_state_dict(torch.load(os.path.join(os.path.abspath(a.models), 'evolve_ir50/backbone_ir50_ms1m_epoch120.pth'), map_location='cpu'))
net = net.to(dev).eval()

@torch.no_grad()
def embed(batch, bgr):
    x = torch.from_numpy(np.stack(batch)).float().permute(0, 3, 1, 2) / 255
    if bgr: x = x.flip(1)
    x = ((x - 0.5) / 0.5).contiguous().to(dev)
    e = net(x) + net(x.flip(3))
    return torch.nn.functional.normalize(e, dim=1).cpu().numpy()

def embed_set(name, root):
    f = os.path.join(OUT, f'emb_{name}.npz')
    if os.path.isfile(f):
        z = np.load(f); print(f'[skip] embeddings {name}', flush=True); return z
    items = list_images(root); t0 = time.time(); last = 0
    res = {k: [] for k in ('al_rgb', 'al_bgr', 'un_rgb', 'un_bgr')}; found = []; errs = {}
    if True:
        buf = []
        for i, r in enumerate(POOL.imap(align, [p for p, _ in items], chunksize=4), 1):
            buf.append(r); found.append(r[2])
            if r[3]: errs[r[3]] = errs.get(r[3], 0) + 1
            if len(buf) == 64 or i == len(items):
                for tag, j in (('al', 0), ('un', 1)):
                    res[f'{tag}_rgb'].append(embed([b[j] for b in buf], False)); res[f'{tag}_bgr'].append(embed([b[j] for b in buf], True))
                buf = []
            if time.time() - last > 15 or i == len(items):
                last = time.time(); el = last - t0
                print(f'  [{name}] {i}/{len(items)}  faces found {sum(found)}  {el / i:.2f} s/img  eta {el / i * (len(items) - i) / 60:.1f} min', flush=True)
    if sum(found) < 0.5 * len(items):
        sys.exit(f'!! {name}: faces found in only {sum(found)}/{len(items)} images; errors {errs}')
    z = {k: np.concatenate(v) for k, v in res.items()}
    z['cls'] = np.array([c for _, c in items]); z['path'] = np.array([os.path.relpath(p, root) for p, _ in items]); z['found'] = np.array(found)
    np.savez(f + '.tmp.npz', **z); os.replace(f + '.tmp.npz', f)
    return np.load(f)

minors = {l.strip() for l in open(a.minors) if l.strip()}
P = embed_set('probes', f'{D}/test')
G = {n: embed_set(n, r) for n, r in sets}
classes = sorted(set(G[sets[0][0]]['cls']))
ci = {c: i for i, c in enumerate(classes)}
plab = np.array([ci[c] for c in P['cls']]); pmin = np.array([c in minors for c in P['cls']])

def acc(gal_emb, gal_cls, key):
    gl = np.array([ci[c] for c in gal_cls])
    T = np.stack([gal_emb[gl == i].mean(0) for i in range(len(classes))]); T /= np.linalg.norm(T, axis=1, keepdims=True)
    pr = (P[key] @ T.T).argmax(1); ok = pr == plab
    return dict(acc=100 * ok.mean(), n=int(len(ok)), acc_minors=100 * ok[pmin].mean(), n_minors=int(pmin.sum()))

res = dict(protocol=__doc__.split('\n')[0], faces_found={n: f'{int(g["found"].sum())}/{len(g["found"])}' for n, g in G.items()},
           faces_found_probes=f'{int(P["found"].sum())}/{len(P["found"])}')
cn = sets[0][0]
choice = {}
for tag in ('al', 'un'):
    r = {o: acc(G[cn][f'{tag}_{o}'], G[cn]['cls'], f'{tag}_{o}')['acc'] for o in ('rgb', 'bgr')}
    choice[tag] = max(r, key=r.get); res[f'channel_order_{tag}'] = dict(clean_acc=r, chosen=choice[tag])
# all-classes protected galleries
for tag, lab in (('al', 'aligned'), ('un', 'unaligned')):
    k = f'{tag}_{choice[tag]}'
    res[lab] = {n: acc(G[n][k], G[n]['cls'], k) for n, _ in sets}
    # minors-only galleries: adults clean + minors protected (embeddings matched by class/stem)
    cl = G[cn]; idx = {os.path.splitext(p)[0]: i for i, p in enumerate(cl['path'])}
    res[lab + '_minors_only'] = {}
    for n, _ in sets[1:]:
        g = G[n]; keep_adult = np.array([c not in minors for c in cl['cls']]); keep_min = np.array([c in minors for c in g['cls']])
        emb = np.concatenate([cl[k][keep_adult], g[k][keep_min]]); cls = np.concatenate([cl['cls'][keep_adult], g['cls'][keep_min]])
        res[lab + '_minors_only'][n] = acc(emb, cls, k)
json.dump(res, open(os.path.join(OUT, 'ir50_result.json'), 'w'), indent=1)
for lab in ('aligned', 'unaligned'):
    print(lab, ' '.join(f"{n} {v['acc']:.1f} (minors' probes {v['acc_minors']:.1f})" for n, v in res[lab].items()), flush=True)
POOL.close()
print('IR50 DONE ->', os.path.join(OUT, 'ir50_result.json'))
