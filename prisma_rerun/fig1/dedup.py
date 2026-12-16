# Probe accuracies with and without the test images that are byte-identical to a train or val file.
import os, glob, csv, json, hashlib, argparse
ap = argparse.ArgumentParser()
ap.add_argument('--data', default='/home/younas/PRISMA/PRISMA_data')
ap.add_argument('--out', required=True)
ap.add_argument('--preds', nargs='*', default=['/home/younas/PRISMA/runs/settle/preds', '/home/younas/PRISMA/runs/final/lowkey_final/preds'])
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
def md5(p):
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
def norm(s):
    s = str(s).strip().replace('\\', '/'); return os.path.splitext('/'.join(s.split('/')[-2:]))[0]
H = {}
for sp in ('train', 'val', 'test'):
    fs = sorted(p for p in glob.glob(f'{a.data}/{sp}/*/*') if os.path.isfile(p))
    for i, p in enumerate(fs, 1):
        H[(sp, norm(os.path.relpath(p, f'{a.data}/{sp}')))] = md5(p)
        if i % 500 == 0 or i == len(fs): print(f'  [hash] {sp} {i}/{len(fs)}', flush=True)
byhash = {}
for (sp, k), h in H.items():
    if sp != 'test': byhash.setdefault(h, []).append(k)
testkeys = {k for (sp, k) in H if sp == 'test'}
dup = {k for (sp, k), h in H.items() if sp == 'test' and h in byhash}
same = {k for k in dup if any(m.split('/')[0] == k.split('/')[0] for m in byhash[H[('test', k)]])}
print(f'probes {len(testkeys)}, duplicated in train/val {len(dup)} (same identity {len(same)}, other identity {len(dup) - len(same)})')
TRUE = {'1', 'true', '1.0', 'yes'}
files = []
for d in a.preds: files += sorted(glob.glob(f'{d}/**/*.csv', recursive=True))
out = {}
print(f'{"predictions":44s} {"n":>5s} {"acc":>7s} {"saved":>7s} {"no-dup":>7s} {"change":>7s}  (n no-dup)')
for f in files:
    with open(f, newline='') as fh: rows = list(csv.DictReader(fh))
    if not rows: print(f'  !! empty {f}'); continue
    cols = list(rows[0].keys()); low = {c.lower(): c for c in cols}
    pc = next((low[c] for c in ('key', 'path', 'file', 'image', 'img') if c in low), None)
    cl = next((low[c] for c in ('class', 'label', 'identity') if c in low), None)
    cc = next((low[c] for c in ('correct', 'is_correct', 'hit') if c in low), None)
    if pc is None or cc is None: print(f'  !! cannot read columns of {f}: {cols}'); continue
    ks = [norm(r[pc]) if '/' in str(r[pc]) or cl is None else norm(f'{r[cl]}/{r[pc]}') for r in rows]
    unk = set(ks) - testkeys
    if unk:
        print(f'  !! {os.path.basename(f)}: {len(rows)} rows, {len(unk)} keys not among the probes (e.g. {sorted(unk)[:2]}); skipped'); continue
    ok = [str(r[cc]).strip().lower() in TRUE for r in rows]
    acc = 100 * sum(ok) / len(ok)
    keep = [o for o, k in zip(ok, ks) if k not in dup]
    acc2 = 100 * sum(keep) / len(keep) if keep else float('nan')
    saved = None; mf = f[:-4] + '.meta.json'
    if os.path.exists(mf):
        m = json.load(open(mf))
        for kk in ('saved', 'saved_acc', 'acc_saved', 'acc'):
            if isinstance(m.get(kk), (int, float)): saved = float(m[kk]); break
    tag = ('NEW ' if '/lowkey_final/' in f else '') + os.path.splitext(os.path.basename(f))[0]
    out[tag] = dict(file=f, n=len(ok), acc=acc, saved=saved, n_no_dup=len(keep), acc_no_dup=acc2)
    sv = f'{saved:7.2f}' if saved is not None else '      -'
    print(f'{tag:44s} {len(ok):5d} {acc:7.2f} {sv} {acc2:7.2f} {acc2 - acc:+7.2f}  ({len(keep)})')
json.dump(dict(duplicated_probes=sorted(dup), same_identity=sorted(same), results=out), open(f'{a.out}/dedup_acc.json', 'w'), indent=1)
print(f'-> {a.out}/dedup_acc.json')
