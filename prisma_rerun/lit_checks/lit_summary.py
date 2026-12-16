"""Writes runs/lit_checks/SUMMARY.txt from the outputs of run_lit.sh (and, for B and E, from existing run files, read only).
Usage: lit_summary.py RUNS"""
import csv, glob, json, os, sys
import numpy as np
R = sys.argv[1]; L = f'{R}/lit_checks'; out = []
def P(s=''): out.append(s); print(s, flush=True)
def J(f):
    try:
        j = json.load(open(f)); return j[-1] if isinstance(j, list) else j
    except Exception: return None
def acc(d, k='clean_test_acc'):
    j = J(f'{d}/results.json'); return None if not j or k not in j else j[k]
def f1(x, w=6): return f'{"n/a":>{w}s}' if x is None else f'{x:{w}.1f}'
def steps(d):
    rows = {}
    for f in sorted(glob.glob(f'{d}/_protect_log*.csv')):
        for r in csv.DictReader(open(f)):
            if (r.get('steps') or '').isdigit(): rows[r['path']] = r
    if not rows: return None
    st = np.array([int(r['steps']) for r in rows.values()]); hv = [float(r['psnr_hvsm_final']) for r in rows.values() if r.get('psnr_hvsm_final')]
    return dict(n=len(st), mean=float(st.mean()), median=float(np.median(st)), capped=float((st >= 1000).mean() * 100), hv=float(np.mean(hv)) if hv else None)
def mse(d):
    j = J(f'{d}/metrics_train.json'); return None if not j else j['summary'].get('mse', {}).get('mean')

P('PRISMA literature checks  (all new outputs in runs/lit_checks; B and E read existing files)')
P('\nA. Frozen matcher, gallery = training images, queries = 1,305 clean probes (53 minors\' probes)')
ir = J(f'{L}/A/ir50_result.json')
if ir:
    P(f"   IR-50 (face.evoLVe, MS1M; LowKey ensemble member). Faces found: {ir['faces_found']}, probes {ir['faces_found_probes']}")
    P(f"   channel order chosen on the clean gallery: aligned {ir['channel_order_al']}, unaligned {ir['channel_order_un']}")
    for lab in ('aligned', 'unaligned'):
        P(f'   {lab:10s} all classes protected:   ' + '  '.join(f"{n} {v['acc']:.1f}" for n, v in ir[lab].items()))
        P(f'   {lab:10s} minors only protected (minors\' probes, n={next(iter(ir[lab].values()))["n_minors"]}): unprotected {ir[lab][next(iter(ir[lab]))]["acc_minors"]:.1f}  '
          + '  '.join(f"{n} {v['acc_minors']:.1f}" for n, v in ir[lab + '_minors_only'].items()))
else: P('   IR-50: not available')
P('   FaceNet (frozen, VGGFace2), minors-only galleries (adults clean, minors protected), minors\' probes:')
for n in ('clean', 'prisma', 'lowkey', 'fawkes_mid'):
    j = J(f'{L}/A/facenet_minors_{n}.json')
    P(f"     {n:11s} minors' probes {f1(j and j.get('acc_subset'))} (n={j and j.get('n_subset')})   all probes {f1(j and j.get('acc'))}")
P('   FaceNet existing all-classes runs (reference, read only):')
for f in sorted(glob.glob(f'{R}/facenet/*.json')):
    j = J(f); 
    if j and 'acc' in j: P(f"     {os.path.basename(f):28s} acc {j['acc']:.1f}  minors' probes {f1(j.get('acc_subset'))}  gallery {j.get('gallery')}")

P('\nB. Ablation runs: mean accepted updates per image and mean MSE (8-bit levels^2), training set')
for n, d in (('full PRISMA', f'{R}/prot_hvsm'), ('no smoothing', f'{R}/prot_hvsm_nosmooth')):
    s = steps(f'{d}/train'); m = mse(d)
    P(f"   {n:13s} updates mean {f1(s and s['mean'])} median {f1(s and s['median'])} capped {f1(s and s['capped'])}%  final PSNR-HVS-M {f1(s and s['hv'])}  MSE {f1(m)}   ({d})")

P('\nC. Sign step x + alpha*sign(m), alpha = 1/255, 37.5 dB stop; victims on clean probes')
for t, lab in (('sign_mu1', 'mu = 1'), ('sign_mu0', 'mu = 0')):
    s = steps(f'{L}/C/prot_{t}/train')
    P(f"   {lab:7s} updates mean {f1(s and s['mean'])} (capped {f1(s and s['capped'])}%, final hv {f1(s and s['hv'])})   ConvNeXt {f1(acc(f'{L}/C/victim_{t}_convnext_base'))}   ResNet101 {f1(acc(f'{L}/C/victim_{t}_resnet101'))}")
P(f"   reference PRISMA (L2-normalised gradient, alpha*m): ConvNeXt {f1(acc(f'{R}/victim_hvsm_convnext_base'))}  ResNet101 {f1(acc(f'{R}/victim_hvsm_resnet101'))}")

P('\nD. JPEG on the protected training and validation images, ConvNeXt Base (standard recipe), clean probes')
for m, lab in (('hvsm', 'PRISMA'), ('fawkes_mid', 'Fawkes mid')):
    base = acc(f'{R}/victim_{m}_convnext_base')
    P(f"   {lab:10s} no JPEG {f1(base)}   q75 {f1(acc(f'{L}/D/victim_{m}_q75'))}   q10 {f1(acc(f'{L}/D/victim_{m}_q10'))}")
P(f"   unprotected ConvNeXt (reference) {f1(acc(f'{R}/surrogate'))}")

P('\nE. VGG16 training logs (early stopping on validation loss, patience 3; best checkpoint kept)')
for m, lab in (('clean', 'unprotected'), ('hvsm', 'PRISMA'), ('lowkey', 'LowKey'), ('fawkes_mid', 'Fawkes mid')):
    j = J(f'{R}/victim_{m}_vgg16/results.json')
    if not j or 'log' not in j: P(f'   {lab}: no results.json log'); continue
    lg = j['log']; b = min(lg, key=lambda r: r['val_loss'])
    P(f"   {lab:12s} stopped after epoch {lg[-1]['epoch']} (best val loss at epoch {b['epoch']})   clean probes {f1(j.get('clean_test_acc'))}")
    P('      epoch  train_loss  val_loss  val_acc')
    for r in lg: P(f"      {r['epoch']:5d}  {r['train_loss']:10.4f}  {r['val_loss']:8.4f}  {r['val_acc']:7.2f}")

P('\nF. 8-bit conversion and decoding')
fj = J(f'{L}/F/fcheck.json')
if fj:
    P('   protect.py: ' + ' | '.join(f'l.{k}: {v}' for k, v in fj['protect_lines'].items()))
    P('   metrics.py: ' + ' | '.join(f'l.{k}: {v}' for k, v in fj['metrics_lines'].items()))
    P(f"   float32 simulation (update clipped at +-8/255, levels 8..247): {fj['float32_sim_k8_to_247']}")
    P(f"   decoders on the {fj['decoders']['images']} originals (cv2 in protect.py vs PIL in metrics.py): {fj['decoders']}")
    for nm in ('cv2', 'pil'):
        s = fj[f'saved_minus_original_{nm}']
        P(f"   saved - original, originals decoded with {nm}: mean L_inf {s['linf_mean']:.2f}, L_inf counts {s['linf_counts']}, mean level {s['mean_level']:+.3f}")
        P(f"      level histogram {s['levels']}")
    P(f"   images with a level <= -9: {fj['images_with_a_level_at_-9_or_below_cv2']}; >= +9: {fj['images_with_a_level_at_+9_or_above_cv2']} (cv2 decode)")
else: P('   not available')

P('\nG. Stage-1 targets from the CelebA-trained ConvNeXt, MTF training images protected with it, ConvNeXt Base victim')
s = steps(f'{L}/G/prot_celeba/train'); tj = J(f'{L}/G/targets_celeba.json')
P(f"   CelebA classes {tj and tj.get('celeba_classes')}; updates mean {f1(s and s['mean'])} (capped {f1(s and s['capped'])}%, final hv {f1(s and s['hv'])})")
P(f"   ConvNeXt clean probes {f1(acc(f'{L}/G/victim_celeba_convnext_base'))}   (PRISMA with our surrogate {f1(acc(f'{R}/victim_hvsm_convnext_base'))}, unprotected {f1(acc(f'{R}/surrogate'))})")
open(f'{L}/SUMMARY.txt', 'w').write('\n'.join(out) + '\n'); print(f'-> {L}/SUMMARY.txt')
