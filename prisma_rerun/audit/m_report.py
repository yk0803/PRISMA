"""Stage M report (momentum audit). Reads only; writes REPORT_M.txt and REPORT_M.json in the audit folder.
Usage: m_report.py RUNS AUDIT"""
import glob, json, os, sys
import numpy as np
from scipy.stats import spearmanr
R, A = sys.argv[1], sys.argv[2]
MM = f'{A}/M'; PRD = f'{A}/B2/preds'; NP = f'{MM}/preds'
ARCHS = ['convnext_base', 'resnet101', 'vgg16', 'efficientnet_b0', 'mobilenet_v3_large', 'dinov2_vitb14']
SH = dict(convnext_base='ConvNeXt', resnet101='ResNet101', vgg16='VGG16', efficientnet_b0='EffNet', mobilenet_v3_large='MobileNet', dinov2_vitb14='DINOv2')
out, J = [], {}
def P(s=''): out.append(s); print(s, flush=True)
def jl(p):
    try: return json.load(open(p))
    except Exception: return None
def acc(stem):
    for d in (NP, PRD):
        m = jl(f'{d}/{stem}.meta.json')
        if m: return None if m['status'] == 'MISMATCH' else m['acc']
    return None
f1 = lambda x: '  n/a' if x is None else f'{x:5.1f}'
proxy = {os.path.basename(f)[:-5]: jl(f) for f in sorted(glob.glob(f'{MM}/proxy/*.json'))}
logs = {}
for f in [f'{A}/A2_log_audit.json', f'{A}/B1_log_audit.json'] + sorted(glob.glob(f'{MM}/logs_*.json')):
    for k, v in (jl(f) or {}).items():
        if 'steps' in v: logs[k] = v
def lg(name):
    for k in (name, name.replace('g_', '', 1)):
        v = logs.get(k)
        if v: return v
    return None

# 1. proxy validation against the trained victims of stage B
P('1. PROXY VALIDATION: proxy own-identity rate on 256 protected training images (clean-trained model) vs victim accuracy on 1,305 clean probes (victim trained on the protected set)')
VAR = ['full', 'nomom_a2', 'full_a32', 'nomom_a32', 'nosmooth', 'noaug']
P(f'{"variant":12s}' + ''.join(f'{SH[a]:>17s}' for a in ARCHS) + '   (proxy / victim)')
xs, ys, per = [], [], {a: ([], []) for a in ARCHS}
for v in VAR:
    row = f'{v:12s}'
    for a in ARCHS:
        p = (proxy.get(v) or {}).get(a, {}).get('own'); q = acc(f'{v}_{a}')
        row += f'      {f1(p)} / {f1(q)}'
        if p is not None and q is not None: xs.append(p); ys.append(q); per[a][0].append(p); per[a][1].append(q)
    P(row)
val = {}
for a in ARCHS:
    if len(per[a][0]) >= 4: val[a] = float(spearmanr(*per[a]).correlation)
if len(xs) >= 6: val['pooled'] = float(spearmanr(xs, ys).correlation)
P('Spearman rho: ' + '  '.join(f'{SH.get(k, k)} {v:+.2f}' for k, v in val.items()))
J['proxy_validation'] = val
if 'clean' in proxy:
    c = proxy['clean']; P('clean images: own ' + ' '.join(f'{SH[a]} {c[a]["own"]:.1f}' for a in ARCHS) + f'  cos {c["cos"]:.3f}')

# 2. grid on the subset
P('\n2. GRID on the same 256 training images (mu = momentum decay, alpha in /255; L2 = protect.py update, sign = canonical MI-FGSM)')
P(f'{"config":16s} {"rule":5s} {"mu":>4s} {"alpha":>6s} {"steps":>7s} {"capped":>7s} {"hv":>6s} {"mse":>6s} {"mse_y":>6s} {"cos":>6s} {"sur own":>8s} {"tr own":>7s} {"tr tgt":>7s}')
grid = {}
def cfg(n):
    if n.startswith(('g_', 's_')):
        t = n.split('_'); mu = {'m1': 1, 'm09': .9, 'm05': .5, 'm0': 0}[t[1]]; al = t[2][1:]
        al = 0.0765 if al == 'tiny' else float(al)          # 0.0003 = 0.0765/255
        return ('sign' if n[0] == 's' else 'L2'), mu, al, ('43' if n.endswith('s43') else '42')
    return None
for n in sorted((n for n in proxy if cfg(n)), key=lambda n: (cfg(n)[0], -cfg(n)[1], cfg(n)[2], cfg(n)[3])):
    c = cfg(n)
    p, l = proxy[n], lg(n)
    st = l['steps']['mean'] if l else None; cap = 100 * l['share_capped'] if l else None; hv = l['final_psnr_hvsm']['mean'] if l else None
    grid[n] = dict(rule=c[0], mu=c[1], alpha=c[2], seed=c[3], steps=st, capped=cap, hv=hv, mse=p['mse'], mse_y=p['mse_y'], cos=p['cos'],
                   sur_own=p['convnext_base']['own'], tr_own=p['transfer_own_mean'], tr_tgt=p['transfer_tgt_mean'])
    g = grid[n]
    P(f'{n:16s} {g["rule"]:5s} {g["mu"]:4.1f} {g["alpha"]:6.3g} {f1(st):>7s} {f1(cap):>7s} {(f"{hv:6.2f}" if hv else "   n/a")} {g["mse"]:6.2f} {g["mse_y"]:6.2f} '
      f'{g["cos"]:6.3f} {g["sur_own"]:8.1f} {g["tr_own"]:7.1f} {g["tr_tgt"]:7.1f}')
J['grid'] = grid
# seed noise of the proxy on the subset
noise = []
for a, b in [('g_m1_a2', 'g_m1_a2_s43'), ('g_m1_a32', 'g_m1_a32_s43'), ('g_m0_a32', 'g_m0_a32_s43')]:
    if a in grid and b in grid: noise.append(abs(grid[a]['tr_own'] - grid[b]['tr_own'])); P(f'  protection-seed difference {a} vs {b}: transfer own {grid[a]["tr_own"]:.1f} vs {grid[b]["tr_own"]:.1f}')
nz = max(noise) if noise else None
J['grid_seed_noise_max'] = nz
# momentum vs none at matched budget: best per mu (all at the 37.5 dB budget, uncapped)
P('  best (lowest transfer own) uncapped setting per rule and mu:')
best = {}
for n, g in grid.items():
    if g['seed'] != '42' or (g['capped'] or 0) > 5: continue
    k = (g['rule'], g['mu'])
    if k not in best or g['tr_own'] < grid[best[k]]['tr_own']: best[k] = n
for k in sorted(best):
    g = grid[best[k]]; P(f'    {k[0]:4s} mu {k[1]:3.1f}: {best[k]:14s} transfer own {g["tr_own"]:5.1f}  tgt {g["tr_tgt"]:5.1f}  steps {f1(g["steps"])}')
J['grid_best'] = {f'{k[0]}_mu{k[1]}': v for k, v in best.items()}

# 3. full scale: victims on 1,305 clean probes, McNemar
P('\n3. FULL TRAINING SET, victims trained on the protected set, accuracy on 1,305 clean probes (lower = stronger)')
FS = [('full', PRD, 'momentum mu=1, alpha 2/255, seed 42 (PRISMA)'), ('fulltiny', NP, 'momentum mu=1, alpha 0.0765/255, seed 42'),
      ('full_a32', PRD, 'momentum mu=1, alpha 32/255, seed 42'), ('full_a32s43', NP, 'momentum mu=1, alpha 32/255, seed 43'),
      ('nomom_a32', PRD, 'no momentum, alpha 32/255, seed 42'), ('nomom_a32s43', NP, 'no momentum, alpha 32/255, seed 43'),
      ('nomom_a2', PRD, 'no momentum, alpha 2/255 (capped at 1,000 steps)')]
A3 = ['convnext_base', 'resnet101', 'dinov2_vitb14']
P(f'{"set":14s} {"steps":>7s} {"capped":>7s} {"hv":>6s}' + ''.join(f'{SH[a]:>11s}' for a in A3) + '   description')
for t, d, desc in FS:
    l = lg(t)
    st = l['steps']['mean'] if l else None; cap = 100 * l['share_capped'] if l else None
    hv = f"{l['final_psnr_hvsm']['mean']:6.2f}" if l else '   n/a'
    P(f'{t:14s} {f1(st):>7s} {f1(cap):>7s} {hv}' + ''.join(f'{f1(acc(t + "_" + a)):>11s}' for a in A3) + f'   {desc}')
pairs = jl(f'{MM}/pairs.json') or {}
def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); adj = [0.0] * len(ps); run = 0.0
    for r, i in enumerate(o): run = max(run, min(1.0, (len(ps) - r) * ps[i])); adj[i] = run
    return adj
fam = {}
for lab, r in pairs.items(): fam.setdefault(lab.split(': ', 1)[1], []).append((lab, r))
P('\n   paired tests (exact McNemar; Holm within each comparison across architectures; b01 = first correct & second wrong)')
for f, rows in fam.items():
    adj = holm([r['p'] for _, r in rows])
    for (lab, r), h in zip(rows, adj):
        r['p_holm'] = h
        P(f'   {lab:90s} {r["accA"]:5.1f} vs {r["accB"]:5.1f}  diff {r["accA"] - r["accB"]:+5.1f}  b01={r["b01"]:4d} b10={r["b10"]:4d}  Holm p={h:.3g}')
J['pairs'] = pairs

# 4. victim-seed spread
P('\n4. VICTIM-TRAINING SEED (same protected images, victim retrained with seeds 42/43/44)')
vs = {}
for v in ['full', 'full_a32', 'nomom_a32']:
    for a in ['convnext_base', 'resnet101']:
        x = [acc(f'{v}_{a}'), acc(f'vseed_{v}_{a}_s43'), acc(f'vseed_{v}_{a}_s44')]
        y = [z for z in x if z is not None]
        vs[f'{v}_{a}'] = dict(seeds=x, range=(max(y) - min(y)) if len(y) > 1 else None)
        P(f'   {v:10s} {SH[a]:10s} ' + ' '.join(f1(z) for z in x) + (f'   range {max(y) - min(y):4.1f}' if len(y) > 1 else ''))
J['victim_seed'] = vs

# 5. verdict facts (computed, no interpretation beyond the sign and significance)
P('\n5. FACTS FOR THE VERDICT')
def fam_sum(key):
    rows = [r for lab, r in pairs.items() if lab.split(': ', 1)[1] == key]
    if not rows: return f'{key}: not available'
    lo = sum(r['accA'] < r['accB'] and r['p_holm'] < .05 for r in rows); hi = sum(r['accA'] > r['accB'] and r['p_holm'] < .05 for r in rows)
    return f'{key}: first lower (stronger) and significant on {lo}/{len(rows)}, first higher and significant on {hi}/{len(rows)}'
for k in ['momentum alpha tiny vs no momentum 32/255 (equal steps, both at budget)', 'momentum vs none, alpha 32/255, protection seed 42',
          'momentum vs none, alpha 32/255, protection seed 43', 'momentum, alpha tiny vs 2/255', 'no momentum 32/255, protection seed 43 vs 42',
          'momentum 32/255, protection seed 43 vs 42', 'momentum vs none 32/255, victim seed 43', 'momentum vs none 32/255, victim seed 44']:
    P('  ' + fam_sum(k))
if nz is not None: P(f'  proxy protection-seed noise (max |diff| of transfer own on the subset): {nz:.1f} points')
if 'pooled' in val: P(f'  proxy vs victim Spearman (pooled over 6 variants x 6 victims): {val["pooled"]:+.2f}')
open(f'{A}/REPORT_M.txt', 'w').write('\n'.join(out) + '\n'); json.dump(J, open(f'{A}/REPORT_M.json', 'w'), indent=1)
print(f'REPORT M DONE -> {A}/REPORT_M.txt')
