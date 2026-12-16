import csv, glob, json, os
import numpy as np
from scipy.stats import binomtest
R = '/home/younas/PRISMA/runs'; OUT = f'{R}/hvsm_thr'; P = f'{R}/settle/preds'
THRS = os.environ.get('THRS', '40.0 42.0').split()
ARCH = ['convnext_base', 'resnet101']
def pp(f):
    with open(f, newline='') as h: return {r['key']: r['correct'].strip().lower() in ('1', 'true', '1.0') for r in csv.DictReader(h)}
def steps(d):
    v = []
    for f in glob.glob(f'{d}/_protect_log*.csv'):
        last = {}
        for r in csv.DictReader(open(f)): last[r['path']] = int(r['steps'])
        v += list(last.values())
    return np.array(v)
def q(name):
    f = f'{OUT}/metrics/{name}.json'
    if not os.path.isfile(f): return None
    s = json.load(open(f))['summary']; return {k: s[k]['mean'] for k in ('psnr_hvsm', 'ssim', 'lpips', 'mse', 'linf')}
sets = [('37.5', f'{R}/prot_hvsm/train', {a: (f'{P}/all_hvsm_{a}.csv', f'{R}/victim_hvsm_{a}/results.json') for a in ARCH})]
for t in THRS:
    sets.append((t, f'{OUT}/prot_{t}/train', {a: (f'{OUT}/preds/thr{t}_{a}.csv', f'{OUT}/victim_{t}_{a}/results.json') for a in ARCH}))
tests = []
for t, d, v in sets:
    for a in ARCH:
        u = pp(f'{P}/clean_{a}.csv'); x = pp(v[a][0]); ks = sorted(u)
        A = np.array([x[k] for k in ks]); U = np.array([u[k] for k in ks])
        b01 = int(np.sum(A & ~U)); b10 = int(np.sum(~A & U))
        p = binomtest(min(b01, b10), b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
        j = json.load(open(v[a][1]))
        tests.append(dict(t=t, a=a, acc=100 * A.mean(), unp=100 * U.mean(), held=j.get('val_acc', float('nan')), b01=b01, b10=b10, p=p))
o = np.argsort([x['p'] for x in tests]); run = 0
for i, k in enumerate(o): run = max(run, min(1, (len(tests) - i) * tests[k]['p'])); tests[k]['holm'] = run
L = []; w = L.append
w('PRISMA at higher PSNR-HVS-M thresholds (9 Nov 2026). Published configuration (protect.py --mode corrected --stop psnrhvsm,')
w('mu 1, alpha 2/255, input blur, augmentation), only --hvsm-thr changed. Quality: metrics.py, 3,973 training images, native resolution.')
w('Victims: train_fr.py standard recipe, seed 42, trained on the protected train/val; accuracy on the 1,305 clean probes;')
w('held-out = protected validation images. McNemar: exact, paired by probe, vs the unprotected victim of the same architecture;')
w('Holm over the 6 tests (3 thresholds x 2 architectures). b01 = protected-trained correct, unprotected wrong; b10 = the reverse.')
w('')
w(f'{"set":12s} {"steps":>6s} {"capped%":>7s} {"PSNR-HVS-M":>10s} {"SSIM":>6s} {"LPIPS":>6s} {"MSE":>6s} {"L_inf":>6s}   '
  f'{"ConvNeXt clean":>14s} {"held-out":>8s}  {"ResNet101 clean":>15s} {"held-out":>8s}')
for t, d, v in sets:
    s = steps(d); qq = q(f'prisma_{t}') or {}
    r = {x['a']: x for x in tests if x['t'] == t}
    w(f'{"PRISMA " + t:12s} {s.mean() if len(s) else float("nan"):6.1f} {100 * np.mean(s >= 1000) if len(s) else float("nan"):7.1f} '
      f'{qq.get("psnr_hvsm", float("nan")):10.2f} {qq.get("ssim", float("nan")):6.3f} {qq.get("lpips", float("nan")):6.3f} '
      f'{qq.get("mse", float("nan")):6.2f} {qq.get("linf", float("nan")):6.2f}   '
      f'{r["convnext_base"]["acc"]:14.1f} {r["convnext_base"]["held"]:8.1f}  {r["resnet101"]["acc"]:15.1f} {r["resnet101"]["held"]:8.1f}')
for s in ('low', 'min'):
    qq = q(f'fawkes_{s}')
    if qq is None: w(f'{"Fawkes " + s:12s} not available ({R}/prot_fawkes_{s}/train not found)'); continue
    acc = ''
    for cand in glob.glob(f'{R}/victim_fawkes_{s}_convnext_base/results.json'):
        acc = f'   ConvNeXt clean {json.load(open(cand))["clean_test_acc"]:.1f} ({cand})'
    w(f'{"Fawkes " + s:12s} {"":6s} {"":7s} {qq["psnr_hvsm"]:10.2f} {qq["ssim"]:6.3f} {qq["lpips"]:6.3f} {qq["mse"]:6.2f} {qq["linf"]:6.2f}{acc}')
u = {a: next(x['unp'] for x in tests if x['a'] == a) for a in ARCH}
w(f'{"Unprotected":12s} {"":6s} {"":7s} {"":10s} {"":6s} {"":6s} {"":6s} {"":6s}   {u["convnext_base"]:14.1f} {"":8s}  {u["resnet101"]:15.1f}')
w('')
w('McNemar vs unprotected')
for x in tests:
    w(f'   {x["t"]:5s} dB {x["a"]:14s} {x["acc"]:5.1f} vs {x["unp"]:5.1f}  b01 {x["b01"]:4d}  b10 {x["b10"]:4d}  p {x["p"]:.3g}  Holm {x["holm"]:.3g}')
w('')
w('Sources: protected sets ' + OUT + '/prot_<thr>/{train,val} (37.5: ' + R + '/prot_hvsm); quality ' + OUT + '/metrics/<set>.json;')
w('victims ' + OUT + '/victim_<thr>_<arch>/results.json (37.5: ' + R + '/victim_hvsm_<arch>); per-probe ' + OUT + '/preds/thr<thr>_<arch>.csv')
w('(37.5: ' + P + '/all_hvsm_<arch>.csv); unprotected ' + P + '/clean_<arch>.csv; steps from _protect_log*.csv in each protected train folder.')
open(f'{OUT}/SUMMARY.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
