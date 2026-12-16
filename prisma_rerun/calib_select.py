"""Pick each baseline's calibration setting closest to PRISMA's image quality on the same calibration subset.
Rule: gentler than PRISMA on <=2 of {PSNR-HVS-M, SSIM, LPIPS, MSE}; among those, smallest mean |relative deviation|;
tie -> stronger setting. L-inf reported, not matched."""
import os, glob, json, subprocess
R = os.path.expanduser('~/PRISMA/runs'); C = f'{R}/calib'
P = os.environ.get('PRISMA_PROT', f'{R}/prot_corrected/train'); DEV = os.environ.get('DEV', 'cuda:1')
CODE = os.path.expanduser('~/PRISMA/prisma_rerun')
pm = f'{C}/prisma/metrics.json'
if not os.path.exists(pm):
    for c in sorted(os.listdir(f'{C}/clean')):
        d = f'{C}/clean/{c}'
        if not os.path.isdir(d): continue
        os.makedirs(f'{C}/prisma/{c}', exist_ok=True)
        for f in os.listdir(d):
            st = os.path.splitext(f)[0]
            h = glob.glob(f'{glob.escape(P)}/{glob.escape(c)}/{glob.escape(st)}.*')
            assert h, f'PRISMA image missing for {c}/{f}'
            l = f'{C}/prisma/{c}/{os.path.basename(h[0])}'
            if not os.path.lexists(l): os.symlink(h[0], l)
    print('computing PRISMA metrics on the calibration subset...', flush=True)
    subprocess.run(['python', 'metrics.py', '--clean', f'{C}/clean', '--prot', f'{C}/prisma', '--out', pm,
                    '--device', DEV], cwd=CODE, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
M = ['psnr_hvsm', 'ssim', 'lpips', 'mse', 'linf']; CORE = M[:4]
UP = {'psnr_hvsm': 1, 'ssim': 1, 'lpips': -1, 'mse': -1, 'linf': -1}
load = lambda f: {k: json.load(open(f))['summary'][k]['mean'] for k in M}
p = load(pm)
fmt = lambda v: ' '.join(f'{v[k]:>9.4g}' for k in M)
print(f'{"setting":<26}' + ' '.join(f'{k:>9}' for k in M) + '   gentler  meandev')
print(f'{"PRISMA (reference)":<26}' + fmt(p))
rows = []
for f in sorted(glob.glob(f'{C}/*/metrics.json')):
    n = f.split('/')[-2]
    if n == 'prisma': continue
    b = load(f)
    dev = {k: UP[k] * (b[k] - p[k]) / abs(p[k]) for k in M}
    ng = sum(dev[k] > 0 for k in CORE); sc = sum(abs(dev[k]) for k in CORE) / 4
    rows.append((n.split('_')[0], n, b, ng, sc))
    print(f'{n:<26}' + fmt(b) + f'   {ng}/4      {sc:6.1%}')
print()
for m in sorted({r[0] for r in rows}):
    ok = sorted([r for r in rows if r[0] == m and r[3] <= 2], key=lambda r: (round(r[4], 3), r[2]['psnr_hvsm']))
    print(f'{m}: PICK {ok[0][1]}' if ok else f'{m}: no balanced setting yet -> extend the grid stronger')
