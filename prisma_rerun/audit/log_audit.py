"""A2: per-image steps, freeze reason and final PSNR-HVS-M from protect.py's own per-image logs (read only).
Usage: log_audit.py OUT_JSON name=dir [name=dir ...]   (dir = a protected train/ or val/ folder)
steps = accepted steps. An image is
  'capped'   if steps >= cap (1000): stopped by the step cap,
  'frozen'   if 0 < steps < cap: stopped because its next step would fall below the threshold (discarded),
  'unchanged' if steps == 0: its first step was already discarded, the saved image equals the original."""
import csv, glob, json, os, sys
import numpy as np
out, specs = sys.argv[1], sys.argv[2:]
CAP, THR = 1000, 37.5
res = {}
for spec in specs:
    name, d = spec.split('=', 1)
    files = sorted(glob.glob(os.path.join(d, '_protect_log*.csv')))
    rows = {}
    for f in files:
        for r in csv.DictReader(open(f)):
            if r.get('path') in (None, 'path') or not r.get('steps', '').isdigit(): continue
            rows[r['path']] = r                      # last entry wins (resumed shards append)
    if not rows:
        res[name] = dict(dir=d, error='no _protect_log*.csv'); print(f'{name}: no logs in {d}'); continue
    st = np.array([int(r['steps']) for r in rows.values()])
    hv = np.array([float(r['psnr_hvsm_final']) if r.get('psnr_hvsm_final') not in (None, '') else np.nan for r in rows.values()])
    npng = len(glob.glob(os.path.join(d, '*', '*.png')))
    q = lambda a, p: float(np.nanpercentile(a, p))
    res[name] = dict(dir=d, logged_images=int(len(st)), png_on_disk=npng,
                     steps=dict(mean=float(st.mean()), median=q(st, 50), p5=q(st, 5), p95=q(st, 95), min=int(st.min()), max=int(st.max())),
                     share_capped=float((st >= CAP).mean()), share_frozen_by_discard=float(((st > 0) & (st < CAP)).mean()),
                     share_unchanged=float((st == 0).mean()),
                     final_psnr_hvsm=dict(mean=float(np.nanmean(hv)), min=float(np.nanmin(hv)), p50=q(hv, 50), p95=q(hv, 95), max=float(np.nanmax(hv))),
                     margin_above_thr_median=q(hv - THR, 50),
                     steps_hist=np.histogram(st, bins=[0, 1, 50, 100, 150, 200, 300, 500, 750, 999, 1000, 10**6])[0].tolist())
    r = res[name]
    print(f"{name:22s} n={r['logged_images']:5d} (png {npng:5d}) steps mean {r['steps']['mean']:7.1f} median {r['steps']['median']:6.0f} "
          f"[{r['steps']['min']}..{r['steps']['max']}]  capped {100*r['share_capped']:5.1f}%  frozen {100*r['share_frozen_by_discard']:5.1f}%  "
          f"unchanged {100*r['share_unchanged']:4.1f}%  final hv mean {r['final_psnr_hvsm']['mean']:.2f} min {r['final_psnr_hvsm']['min']:.2f} "
          f"max {r['final_psnr_hvsm']['max']:.2f}", flush=True)
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(res, open(out, 'w'), indent=1)
print('LOG AUDIT DONE ->', out)
