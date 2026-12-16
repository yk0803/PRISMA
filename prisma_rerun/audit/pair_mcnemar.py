"""Exact McNemar (paired by probe) and Wilson CIs for listed pairs of per-probe prediction files.
Usage: pair_mcnemar.py PREDDIR OUTJSON  A|B|label ...   (A, B = file stems in PREDDIR or absolute stems; MISMATCH files skipped)"""
import csv, json, math, os, sys
from scipy.stats import binomtest
P, out, pairs = sys.argv[1], sys.argv[2], sys.argv[3:]
def load(n):
    n = n if os.path.isabs(n) else os.path.join(P, n)
    m = n + '.meta.json'
    if not os.path.isfile(m) or json.load(open(m))['status'] == 'MISMATCH': return None
    return {r['key']: r['correct'] == '1' for r in csv.DictReader(open(n + '.csv'))}
def wil(k, n, z=1.959964):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)
res = {}
for pr in pairs:
    A, B, lab = pr.split('|', 2); X, Y = load(A), load(B)
    if X is None or Y is None: print(f'{lab:60s} not available ({A} / {B})'); continue
    ks = sorted(set(X) & set(Y)); n = len(ks); ka = sum(X[k] for k in ks); kb = sum(Y[k] for k in ks)
    b01 = sum(X[k] and not Y[k] for k in ks); b10 = sum(Y[k] and not X[k] for k in ks)
    p = 1.0 if b01 + b10 == 0 else binomtest(min(b01, b10), b01 + b10, 0.5).pvalue
    (la, ha), (lb, hb) = wil(ka, n), wil(kb, n)
    res[lab] = dict(A=os.path.basename(A), B=os.path.basename(B), n=n, accA=100 * ka / n, ciA=[la, ha], accB=100 * kb / n, ciB=[lb, hb], b01=b01, b10=b10, p=p)
    print(f'{lab:60s} {100*ka/n:5.1f} [{la:4.1f},{ha:4.1f}] vs {100*kb/n:5.1f} [{lb:4.1f},{hb:4.1f}]  b01={b01:4d} b10={b10:4d}  p={p:.3g}', flush=True)
json.dump(res, open(out, 'w'), indent=1); print('PAIRS DONE ->', out)
