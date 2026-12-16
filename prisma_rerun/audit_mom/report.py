import csv, glob, json, os, sys
import numpy as np
R = '/home/younas/PRISMA/runs'; OUT = f'{R}/audit_mom'
SUB = [l.strip() for l in open(f'{R}/audit/M/subset/subset.txt') if l.strip()]
KEYS = {os.path.splitext(k)[0] for k in SUB}
A2, A32, A64, A128 = 0.00784313725, 0.12549019608, 0.25098039216, 0.50196078431
def args_of(name):
    if name.startswith('A_'):
        mu, al = name[3:].split('_a'); return f'--mom-norm --decay {mu} --alpha {dict(zip(["32","64","128"],[A32,A64,A128]))[al]}'
    return ''
def steps_of(name):
    logs = {'ref_prisma': f'{R}/prot_hvsm/train', 'ref_nosmooth': f'{R}/prot_hvsm_nosmooth/train'}.get(name, f'{OUT}/prot/{name}')
    st = {}
    for f in glob.glob(f'{logs}/_protect_log*.csv'):
        for r in csv.DictReader(open(f)):
            k = '/'.join(r['path'].replace('\\', '/').split('/')[-2:]); k = os.path.splitext(k)[0]
            if k in KEYS: st[k] = int(r['steps'])
    return st
def row(name):
    m = f'{OUT}/metrics/{name}.json'; x = f'{OUT}/proxy/{name}.json'
    if not (os.path.isfile(m) and os.path.isfile(x)): return None
    s = json.load(open(m))['summary']; p = json.load(open(x)); st = steps_of(name)
    v = np.array(list(st.values())) if st else np.array([np.nan])
    mx = 10 if name.startswith('C_') else 1000
    return dict(name=name, n=len(st), steps=float(np.nanmean(v)), capped=100 * float(np.mean(v >= mx)) if st else float('nan'),
                hv=s['psnr_hvsm']['mean'], mse=s['mse']['mean'], lpips=s['lpips']['mean'],
                own=p['transfer_own_mean'], tgt=p['transfer_tgt_mean'], sur=p['convnext_base']['own'])
if '--best-a' in sys.argv:
    rows = [r for r in (row(os.path.basename(d)) for d in sorted(glob.glob(f'{OUT}/prot/A_*'))) if r and r['capped'] < 5]
    if not rows: sys.exit('no uncapped A run')
    b = min(rows, key=lambda r: r['own']); print(b['name'], args_of(b['name'])); sys.exit(0)
DESC = {'ref_prisma': 'current PRISMA (prot_hvsm), mu 1, alpha 2/255, input blur',
        'ref_nosmooth': 'current update, no smoothing (prot_hvsm_nosmooth)'}
names = ['ref_prisma', 'ref_nosmooth'] + sorted(os.path.basename(d) for d in glob.glob(f'{OUT}/prot/A_*'))
names += sorted(os.path.basename(d) for d in glob.glob(f'{OUT}/prot/B_*'))
best = open(f'{OUT}/state/bestA.txt').read().split()[0] if os.path.isfile(f'{OUT}/state/bestA.txt') else '?'
for n in names:
    if n.startswith('A_'):
        mu, al = n[3:].split('_a'); DESC[n] = f'fixed step: alpha*mom/||mom||, mu {mu}, alpha {al}/255, input blur'
    if n.startswith('B_'):
        k = n[-1]; DESC[n] = (f'current update (mu 1, alpha 2/255), no input blur, gradient blur {k}x{k}' if '_cur_' in n
                              else f'best A ({best}), no input blur, gradient blur {k}x{k}')
cn = ['C_m0', 'C_m1', 'C_m0_ti7', 'C_m1_ti7']
DESC.update({'C_m0': 'MI-FGSM sign step, mu 0 (= I-FGSM)', 'C_m1': 'MI-FGSM sign step, mu 1',
             'C_m0_ti7': 'TI-FGSM, mu 0, gradient blur 7x7', 'C_m1_ti7': 'TI-MI-FGSM, mu 1, gradient blur 7x7'})
L = []; w = L.append
w('PRISMA momentum / smoothing check on the 256-image proxy subset (9 Nov 2026)')
w(f'Code: /home/younas/PRISMA/prisma_rerun/protect_mom.py = protect.py + --mom-norm, --ti-grad K, --sign-step (built by audit_mom/mkprotect.py).')
w('Gate: protect_mom.py with no new flags reproduces protect.py, and --sign-step reproduces audit/protect_mifgsm.py, on 16 images:')
for g in ('G_cmp_l2', 'G_cmp_sign'):
    p = f'{OUT}/logs/{g}.log'; w(f'  {g}: ' + (open(p).read().strip().splitlines()[-1] if os.path.isfile(p) else 'missing'))
w('Proxy (audit/proxy.py, clean-trained models): transfer own = mean % of protected images still classified as their identity by')
w('ResNet101, VGG16, EfficientNet-B0, MobileNetV3-L, DINOv2 (lower = stronger); transfer tgt = mean % classified as a Stage-1 target (higher = stronger).')
w('Quality: metrics.py on the same 256 images vs the originals. Src per run: ' + OUT + '/{prot,metrics,proxy}/<run>.')
w('')
hdr = f'{"run":16s} {"steps":>7s} {"capped%":>7s} {"PSNR-HVS-M":>10s} {"MSE":>6s} {"LPIPS":>6s} {"sur own":>7s} {"tr own":>6s} {"tr tgt":>6s}  description'
w('At the 37.5 dB PSNR-HVS-M stop (--mode corrected --stop psnrhvsm --hvsm-thr 37.5)'); w(hdr)
rows = []
for n in names:
    r = row(n)
    if r is None: w(f'{n:16s} missing'); continue
    rows.append(r)
    w(f'{n:16s} {r["steps"]:7.1f} {r["capped"]:7.1f} {r["hv"]:10.2f} {r["mse"]:6.2f} {r["lpips"]:6.3f} {r["sur"]:7.1f} {r["own"]:6.1f} {r["tgt"]:6.1f}  {DESC.get(n, "")}')
w('')
w('Literature conditions (eps 16/255, 10 iterations, sign step alpha 1.6/255, no PSNR stop, augmentation on, no input blur)'); w(hdr)
for n in cn:
    r = row(n)
    if r is None: w(f'{n:16s} missing'); continue
    w(f'{n:16s} {r["steps"]:7.1f} {"n/a":>7s} {r["hv"]:10.2f} {r["mse"]:6.2f} {r["lpips"]:6.3f} {r["sur"]:7.1f} {r["own"]:6.1f} {r["tgt"]:6.1f}  {DESC[n]}')
w('')
ok = [r for r in rows if r['capped'] < 5]
if ok:
    b = min(ok, key=lambda r: r['own'])
    w(f'Lowest transfer own at the 37.5 dB stop (runs with < 5% of images capped): {b["name"]} ({DESC.get(b["name"], "")}): '
      f'transfer own {b["own"]:.1f}, tgt {b["tgt"]:.1f}, {b["steps"]:.0f} steps; current PRISMA: '
      + next((f'{r["own"]:.1f}' for r in rows if r['name'] == 'ref_prisma'), 'n/a') + '.')
open(f'{OUT}/SUMMARY.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
