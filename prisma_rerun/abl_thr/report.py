import csv, glob, json, os
import numpy as np
R = '/home/younas/PRISMA/runs'; OUT = f'{R}/abl_thr'; AM = f'{R}/audit_mom'; MP = f'{R}/audit/M/proxy'
KEYS = {os.path.splitext(l.strip())[0] for l in open(f'{R}/audit/M/subset/subset.txt') if l.strip()}
THR = ['37.5', '40.0', '42.0']
VAR = [('full', 'full PRISMA, mu 1, alpha 2/255'), ('full_a32', 'mu 1, alpha 32/255'), ('nomom_a32', 'no momentum, alpha 32/255'),
       ('nosmooth', 'no input smoothing, mu 1, alpha 2/255'), ('noaug', 'no augmentation, mu 1, alpha 2/255')]
OLD = {'full': 'full', 'full_a32': 'full_a32', 'nomom_a32': 'nomom_a32', 'nosmooth': 'nosmooth', 'noaug': 'noaug'}
def steps(name):
    src = open(f'{OUT}/prot/{name}.src').read().strip() if os.path.isfile(f'{OUT}/prot/{name}.src') else f'{OUT}/prot/{name}'
    st = {}
    for f in glob.glob(f'{src}/_protect_log*.csv'):
        for r in csv.DictReader(open(f)):
            k = os.path.splitext('/'.join(r['path'].replace('\\', '/').split('/')[-2:]))[0]
            if k in KEYS: st[k] = int(r['steps'])
    return np.array(list(st.values()))
def row(name):
    m, x = f'{OUT}/metrics/{name}.json', f'{OUT}/proxy/{name}.json'
    if not (os.path.isfile(m) and os.path.isfile(x)): return None
    s = json.load(open(m))['summary']; p = json.load(open(x)); v = steps(name)
    return dict(n=len(v), steps=v.mean() if len(v) else float('nan'), capped=100 * np.mean(v >= 1000) if len(v) else float('nan'),
                hv=s['psnr_hvsm']['mean'], lpips=s['lpips']['mean'], mse=s['mse']['mean'],
                sur=p['convnext_base']['own'], own=p['transfer_own_mean'], tgt=p['transfer_tgt_mean'])
T = {(t, v): row(f't{t}_{v}') for t in THR for v, _ in VAR}
L = []; w = L.append
w('PRISMA ablation at three PSNR-HVS-M thresholds, 256-image proxy subset (10 Nov 2026). No victims trained.')
w('Protection: unmodified protect.py --mode corrected --stop psnrhvsm --hvsm-thr <thr>. 37.5 dB rows: the existing full protected sets')
w('restricted to the same 256 images (symlinks; sources below). Quality: metrics.py vs the originals; proxy: audit/proxy.py with the')
w('clean-trained models. sur own = ConvNeXt surrogate; transfer own = mean over ResNet101, VGG16, EfficientNet-B0, MobileNetV3-L, DINOv2')
w('(% still classified as the true identity, lower = stronger); transfer tgt = % classified as a Stage-1 target (higher = stronger).')
w('Noise reference (REPORT_M): protection-seed difference in transfer own <= 0.6 points on this subset.')
w('')
w(f'{"thr":5s} {"variant":10s} {"steps":>7s} {"capped%":>7s} {"PSNR-HVS-M":>10s} {"LPIPS":>6s} {"MSE":>6s} {"sur own":>7s} {"tr own":>6s} {"tr tgt":>6s}  description')
for t in THR:
    for v, d in VAR:
        r = T[(t, v)]
        if r is None: w(f'{t:5s} {v:10s} missing'); continue
        w(f'{t:5s} {v:10s} {r["steps"]:7.1f} {r["capped"]:7.1f} {r["hv"]:10.2f} {r["lpips"]:6.3f} {r["mse"]:6.2f} {r["sur"]:7.1f} {r["own"]:6.1f} {r["tgt"]:6.1f}  {d}')
    w('')
w('Cross-check of the 37.5 dB rows against earlier proxy files (transfer own, this run / earlier):')
for v, _ in VAR:
    r = T[('37.5', v)]; f = f'{MP}/{OLD[v]}.json'
    e = json.load(open(f))['transfer_own_mean'] if os.path.isfile(f) else None
    w(f'   {v:10s} {r["own"] if r else float("nan"):5.1f} / ' + (f'{e:5.1f}  ({f})' if e is not None else 'no earlier file'))
for v, n in (('full', 'ref_prisma'), ('nosmooth', 'ref_nosmooth')):
    f = f'{AM}/proxy/{n}.json'
    if os.path.isfile(f): w(f'   {v:10s} audit_mom {n}: {json.load(open(f))["transfer_own_mean"]:5.1f}  ({f})')
w('')
w('Effect of each component on transfer own (variant minus reference at the same threshold; negative = removing the component')
w('strengthens protection). |diff| < 1 point is treated as no effect (seed noise 0.6).')
COMP = [('momentum (mu 1 vs none, both alpha 32/255)', 'nomom_a32', 'full_a32'),
        ('step size (mu 1, alpha 32/255 vs 2/255)', 'full_a32', 'full'),
        ('input smoothing (none vs on)', 'nosmooth', 'full'),
        ('augmentation (none vs on)', 'noaug', 'full')]
for name, a, b in COMP:
    d = []
    for t in THR:
        ra, rb = T[(t, a)], T[(t, b)]; d.append(ra['own'] - rb['own'] if ra and rb else float('nan'))
    ds = [T[(t, a)]['sur'] - T[(t, b)]['sur'] if T[(t, a)] and T[(t, b)] else float('nan') for t in THR]
    def verdict(v):
        if any(np.isnan(v)): return 'incomplete'
        sg = {int(np.sign(x)) for x in v if abs(x) >= 1}
        if not sg: return 'no effect above noise at any threshold'
        if len(sg) == 1: return 'same direction at every threshold where above noise (no reversal)'
        return 'REVERSES between thresholds'
    w(f'   {name:44s} transfer  ' + '  '.join(f'{t} {x:+5.1f}' for t, x in zip(THR, d)) + f'   -> {verdict(d)}')
    w(f'   {"":44s} surrogate ' + '  '.join(f'{t} {x:+5.1f}' for t, x in zip(THR, ds)) + f'   -> {verdict(ds)}')
cf = f'{MP}/clean.json'
if os.path.isfile(cf):
    cj = json.load(open(cf)); w(f'Clean (unprotected) images on the same proxy: transfer own {cj["transfer_own_mean"]:.1f}, '
      f'surrogate own {cj["convnext_base"]["own"]:.1f}  ({cf}). Transfer own close to this value leaves little room to separate variants.')
w('')
w(f'Sources: 37.5 dB sets ' + ', '.join(f'{v}: {open(f"{OUT}/prot/t37.5_{v}.src").read().strip()}' for v, _ in VAR if os.path.isfile(f'{OUT}/prot/t37.5_{v}.src')))
w(f'         40.0/42.0 dB sets {OUT}/prot/t<thr>_<variant>; quality {OUT}/metrics/<run>.json; proxy {OUT}/proxy/<run>.json; steps from _protect_log*.csv')
open(f'{OUT}/SUMMARY.txt', 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
