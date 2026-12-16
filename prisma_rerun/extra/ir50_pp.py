# Nearest-template IR-50 predictions per probe from the embeddings ir50_match.py saved; keeps the embedding key whose
# clean-gallery accuracy reproduces the saved 'aligned' accuracy.
import argparse, json, os, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args()
A = '/home/younas/PRISMA/runs/lit_checks/A'; N = '/home/younas/PRISMA/runs/final/lowkey_final/ir50'
TRAIN = '/home/younas/PRISMA/PRISMA_data/train'
def load(p):
    z = np.load(p, allow_pickle=True); d = {k: z[k] for k in z.files}
    print(f'  {p}: ' + ', '.join(f'{k} {v.dtype} {v.shape}' for k, v in d.items()), flush=True); return d
def floats(o):
    if isinstance(o, dict): return [x for v in o.values() for x in floats(v)]
    if isinstance(o, (int, float)) and not isinstance(o, bool): return [float(o)]
    return []
def split(d):
    em = {k: v for k, v in d.items() if v.ndim == 2 and v.dtype.kind == 'f'}
    n = {v.shape[0] for v in em.values()}
    lab = [k for k, v in d.items() if v.ndim == 1 and v.shape[0] in n and k not in em]
    return em, lab
def predict(G, gl, P):
    def nrm(x):
        n = np.linalg.norm(x, axis=1, keepdims=True); return np.where(n > 0, x / np.maximum(n, 1e-12), 0)
    G = nrm(G.astype(np.float64)); ok = np.abs(G).sum(1) > 0
    cls = sorted(set(gl[ok].tolist())); T = np.stack([G[ok & (gl == c)].mean(0) for c in cls]); T = nrm(T)
    P = nrm(P.astype(np.float64)); valid = np.abs(P).sum(1) > 0
    return np.array(cls, dtype=object)[(P @ T.T).argmax(1)], valid
ja = json.load(open(f'{A}/ir50_result.json')); jn = json.load(open(f'{N}/ir50_result.json'))
print('saved aligned (A):', json.dumps(ja.get('aligned'))); print('saved aligned (new):', json.dumps(jn.get('aligned')))
probes = {'A': load(f'{A}/emb_probes.npz'), 'N': load(f'{N}/emb_probes.npz')}
gal = {'clean': load(f'{A}/emb_clean.npz'), 'prisma': load(f'{A}/emb_prisma.npz'),
       'fawkes': load(f'{A}/emb_fawkes_mid.npz'), 'lowkey': load(f'{N}/emb_lowkey_final.npz')}
pem, plab = split(probes['A']); gem, glab = split(gal['clean'])
print('probe emb keys', list(pem), 'probe label keys', plab, '| gallery emb keys', list(gem), 'gallery label keys', glab)
keys = [k for k in pem if k in gem]
if not keys or not plab or not glab: raise SystemExit('!! could not identify embedding/label arrays')
target = floats(ja.get('aligned', {}).get('clean', ja.get('aligned', {})))
choice = None
for k in keys:
    for pl in plab:
        for gl in glab:
            pred, valid = predict(gal['clean'][k], gal['clean'][gl], probes['A'][k])
            lab = probes['A'][pl]; acc = 100 * np.mean(pred.astype(str) == lab.astype(str))
            hit = any(abs(acc - t) < 0.06 for t in target)
            print(f'  try emb={k} probe_label={pl} gallery_label={gl}: clean acc {acc:.2f} (valid {valid.sum()}) {"MATCH" if hit else ""}')
            if hit and choice is None: choice = (k, pl, gl)
if choice is None: raise SystemExit('!! no combination reproduces the saved clean IR-50 accuracy; per-probe IR-50 not produced')
k, pl, gl = choice
pa, pn = probes['A'], probes['N']
same = pa[k].shape == pn[k].shape and np.allclose(pa[k], pn[k], atol=1e-4) and np.array_equal(pa[pl].astype(str), pn[pl].astype(str))
print('probe embeddings identical in A and new run:', same)
if not same: raise SystemExit('!! probe embeddings differ between runs; pairing by index not valid')
lab = pa[pl].astype(str)
out = {'lab': lab}
for name, d in gal.items():
    pred, valid = predict(d[k], d[gl], pa[k]); out[name] = (pred.astype(str) == lab)
    print(f'  {name}: acc {100 * out[name].mean():.2f}  (n {len(lab)}, probes with a face {valid.sum()})', flush=True)
classes = sorted(c for c in os.listdir(TRAIN) if os.path.isdir(os.path.join(TRAIN, c)))
minors = set(l.strip() for l in open('/home/younas/PRISMA/minors.txt') if l.strip())
names = np.array([classes[int(x)] if x.isdigit() else x for x in lab])
out['minors'] = np.isin(names, list(minors)); print('minors probes:', out['minors'].sum())
np.savez(a.out, **out); print('->', a.out)
