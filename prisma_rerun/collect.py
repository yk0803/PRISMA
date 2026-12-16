"""Aggregate every results.json / eval.json / metrics_*.json under runs/ into one CSV + a markdown table."""
import csv
import glob
import json
import os
import sys

RUNS = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser('~/PRISMA/runs')
rows = []
for f in glob.glob(os.path.join(RUNS, '**', '*.json'), recursive=True):
    try:
        d = json.load(open(f))
    except Exception:
        continue
    tag = os.path.relpath(f, RUNS)
    if 'summary' in d:  # metrics file
        s = d['summary']
        flat = {f'{k}': round(v['mean'], 4) for k, v in s.items() if isinstance(v, dict)}
        rows.append({'file': tag, 'kind': 'metrics', **flat})
    else:
        keep = {k: (round(v, 2) if isinstance(v, float) else v)
                for k, v in d.items() if k.endswith(('_acc', '_n', '_acc_subset', '_n_subset')) or k == 'arch'}
        rows.append({'file': tag, 'kind': 'eval', **keep})

cols = ['file', 'kind', 'arch']
for r in rows:
    for k in r:
        if k not in cols:
            cols.append(k)
out = os.path.join(RUNS, 'SUMMARY.csv')
with open(out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
print(f'wrote {out} ({len(rows)} rows)')
for r in sorted(rows, key=lambda r: r['file']):
    print(r.get('file'), {k: r[k] for k in r if k not in ('file', 'kind') and r[k] != ''})
