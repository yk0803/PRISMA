"""B2: every ablation variant on all six victims. Wilson CIs; exact McNemar (paired by probe), Holm-corrected
within each comparison across the six victims. Only predictions whose recomputed accuracy MATCHES the saved
one are used."""
import csv, json, math, os, sys
from scipy.stats import binomtest
P, out = sys.argv[1], sys.argv[2]
ARCHS = ['convnext_base', 'resnet101', 'vgg16', 'efficientnet_b0', 'mobilenet_v3_large', 'dinov2_vitb14']
def load(v, a):
    m = os.path.join(P, f'{v}_{a}.meta.json')
    if not os.path.isfile(m) or json.load(open(m))['status'] == 'MISMATCH': return None
    return {r['key']: r['correct'] == '1' for r in csv.DictReader(open(os.path.join(P, f'{v}_{a}.csv')))}
def wilson(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)
def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj
CMP = [('nomom_a2', 'full', 'momentum removed, alpha 2/255 both'), ('nomom_a32', 'full_a32', 'momentum removed, alpha 32/255 both'),
       ('full_a32', 'full', 'alpha 32/255 vs 2/255, momentum both'), ('nomom_a32', 'full', 'momentum removed AND alpha x16 (earlier ablation)'),
       ('nosmooth', 'full', 'smoothing removed'), ('noaug', 'full', 'augmentation removed')]
res = {}
print('Accuracy on 1,305 clean probes [95% Wilson CI]')
vs = ['full', 'nomom_a2', 'full_a32', 'nomom_a32', 'nosmooth', 'noaug']
print(f'{"victim":20s}' + ''.join(f'{v:>22s}' for v in vs))
for a in ARCHS:
    row = []
    for v in vs:
        X = load(v, a)
        if X is None: row.append(f'{"n/a":>22s}'); continue
        k, n = sum(X.values()), len(X); lo, hi = wilson(k, n); row.append(f'{100*k/n:7.1f} [{lo:4.1f},{hi:4.1f}]  ')
        res.setdefault('acc', {})[f'{v}_{a}'] = dict(acc=100 * k / n, ci=[lo, hi], n=n)
    print(f'{a:20s}' + ''.join(row))
for A, B, lab in CMP:
    rows = []
    for a in ARCHS:
        X, Y = load(A, a), load(B, a)
        if X is None or Y is None: rows.append((a, None)); continue
        ks = sorted(set(X) & set(Y)); b01 = sum(X[k] and not Y[k] for k in ks); b10 = sum(Y[k] and not X[k] for k in ks)
        p = 1.0 if b01 + b10 == 0 else binomtest(min(b01, b10), b01 + b10, 0.5).pvalue
        rows.append((a, dict(n=len(ks), accA=100 * sum(X[k] for k in ks) / len(ks), accB=100 * sum(Y[k] for k in ks) / len(ks), b01=b01, b10=b10, p=p)))
    adj = iter(holm([r['p'] for _, r in rows if r]))
    print(f'\n## {A} vs {B}: {lab}   (b01 = {A} correct & {B} wrong)')
    for a, r in rows:
        if r is None: print(f'  {a:20s} not available'); continue
        r['p_holm'] = next(adj)
        print(f"  {a:20s} {r['accA']:6.1f} vs {r['accB']:6.1f}  diff {r['accA']-r['accB']:+6.1f}  b01={r['b01']:4d} b10={r['b10']:4d}  p={r['p']:.3g}  Holm {r['p_holm']:.3g}")
    res[f'{A}_vs_{B}'] = {a: r for a, r in rows}
json.dump(res, open(out, 'w'), indent=1)
print('B2 REPORT DONE ->', out)
