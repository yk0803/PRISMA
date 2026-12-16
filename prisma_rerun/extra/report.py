import csv, json, os, numpy as np
from scipy.stats import binomtest
R = '/home/younas/PRISMA/runs'; LF = f'{R}/final/lowkey_final'; X = f'{LF}/extra'
CNN = ['convnext_base', 'resnet101', 'vgg16', 'efficientnet_b0', 'mobilenet_v3_large']
minors = set(l.strip() for l in open('/home/younas/PRISMA/minors.txt') if l.strip())
L = []; w = L.append
def rd(p):
    with open(p, newline='') as f: rows = list(csv.DictReader(f))
    return {r['key']: (r['class'], r['correct'].strip().lower() in ('1', 'true', '1.0')) for r in rows}
def mcn(a, b):
    b01 = int(np.sum(a & ~b)); b10 = int(np.sum(~a & b)); n = b01 + b10
    return b01, b10, (binomtest(min(b01, b10), n, 0.5).pvalue if n else 1.0)
def holm(ps):
    o = np.argsort(ps); m = len(ps); h = np.empty(m); run = 0
    for i, j in enumerate(o): run = max(run, min(1, (m - i) * ps[j])); h[j] = run
    return h
w('SUMMARY_extra (9 Nov 2026). Exact two-sided McNemar paired by probe. b01 = first method correct and second wrong;')
w('b10 = first wrong and second correct. Holm within each comparison family as stated. Accuracies in %.')
w('')
w('1. MINORS-ONLY PROTECTION (adults clean, minors protected), 53 minors\' probes, Holm over the 5 CNNs per comparison')
w(f'   Src PRISMA: {R}/settle/preds/min_hvsm_<arch>.csv;  new LowKey: {X}/preds/min_lowkey_<arch>.csv (saved accuracy reproduced);')
w(f'   unprotected: {R}/settle/preds/clean_<arch>.csv (victim trained on clean images), restricted to the minors\' classes.')
for title, f1, f2 in [('PRISMA vs new LowKey', 'P', 'L'), ('new LowKey vs unprotected', 'L', 'U')]:
    res = []
    for a in CNN:
        d = {'P': rd(f'{R}/settle/preds/min_hvsm_{a}.csv'), 'L': rd(f'{X}/preds/min_lowkey_{a}.csv'), 'U': rd(f'{R}/settle/preds/clean_{a}.csv')}
        ks = sorted(k for k, (c, _) in d['P'].items() if c in minors)
        assert all(set(ks) <= set(v) for v in d.values()), 'probe keys differ'
        A = np.array([d[f1][k][1] for k in ks]); B = np.array([d[f2][k][1] for k in ks])
        res.append((a, len(ks), 100 * A.mean(), 100 * B.mean()) + mcn(A, B))
    h = holm(np.array([r[6] for r in res]))
    w(f'   {title}')
    for r, hh in zip(res, h): w(f'     {r[0]:20s} n {r[1]}  {r[2]:5.1f} vs {r[3]:5.1f}  b01 {r[4]:3d}  b10 {r[5]:3d}  p {r[6]:.3g}  Holm {hh:.3g}')
w('')
w('2. BASELINE REVERSE ATTACK, new LowKey minors-only victims: clean / reverse / protected-train (minors), %')
w(f'   Src: {LF}/runs/victim_lowkey_minors_<arch>/results.json (all accuracy keys printed); summary values from /home/younas/PRISMA/runs/final/SUMMARY.txt')
summ = {'convnext_base': (43.4, 47.2, 99.0), 'resnet101': (35.8, 50.9, 99.0), 'vgg16': (26.4, 28.3, 83.0),
        'efficientnet_b0': (18.9, 41.5, 99.4), 'mobilenet_v3_large': (28.3, 39.6, 99.7)}
for a in CNN:
    c, r, t = summ[a]; w(f'     {a:20s} clean {c:5.1f}  reverse {r:5.1f}  protected-train {t:5.1f}')
    p = f'{LF}/runs/victim_lowkey_minors_{a}/results.json'
    if os.path.exists(p):
        j = json.load(open(p)); w('       results.json: ' + ', '.join(f'{k} {v:.2f}' for k, v in j.items() if 'acc' in k and isinstance(v, (int, float))))
w('')
w('3. FROZEN MATCHERS (gallery = training images under each method), Holm over the 4 comparisons within each matcher and probe set')
def block(name, src, C, mask):
    for pname, m in [('all probes', np.ones_like(mask, bool)), ("minors' probes", mask)]:
        cmp = [('PRISMA vs unprotected', 'prisma', 'clean'), ('new LowKey vs unprotected', 'lowkey', 'clean'),
               ('Fawkes mid vs unprotected', 'fawkes', 'clean'), ('PRISMA vs new LowKey', 'prisma', 'lowkey')]
        res = [(t,) + (100 * C[x][m].mean(), 100 * C[y][m].mean()) + mcn(C[x][m], C[y][m]) for t, x, y in cmp]
        h = holm(np.array([r[5] for r in res]))
        w(f'   {name}, {pname} (n {int(m.sum())})   Src: {src}')
        for r, hh in zip(res, h): w(f'     {r[0]:28s} {r[1]:5.1f} vs {r[2]:5.1f}  b01 {r[3]:4d}  b10 {r[4]:4d}  p {r[5]:.3g}  Holm {hh:.3g}')
F = {k: np.load(f'{X}/facenet/{k}.npz') for k in ('clean', 'prisma', 'fawkes', 'lowkey')}
lab = F['clean']['lab']; assert all(np.array_equal(F[k]['lab'], lab) for k in F), 'FaceNet probe order differs'
keep = F['clean']['keep'].astype(bool)
if keep.shape != lab.shape:
    idx = F['clean']['keep'].astype(int); keep = np.zeros(lab.shape, bool); keep[idx] = True
for k in F:
    j = json.load(open(f'{X}/facenet/{k}.json')); w(f'   FaceNet {k}: recomputed ' + ', '.join(f'{a} {b:.2f}' for a, b in j.items() if isinstance(b, (int, float))))
w(f'   FaceNet reference (saved): {R}/facenet/{{clean,hvsm,fawkes_mid}}.json, {LF}/runs/facenet/lowkey.json')
block('FaceNet (VGGFace2)', f'{X}/facenet/<method>.npz', {k: F[k]['pred'] == lab for k in F}, keep)
I = np.load(f'{X}/ir50_pp.npz', allow_pickle=True)
block('IR-50 (aligned)', f'{X}/ir50_pp.npz (from {R}/lit_checks/A/emb_*.npz and {LF}/ir50/emb_lowkey_final.npz)',
      {k: I[k] for k in ('clean', 'prisma', 'fawkes', 'lowkey')}, I['minors'])
open(f'{LF}/SUMMARY_extra.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L)); print(f'-> {LF}/SUMMARY_extra.txt')
