"""Patch protect.py: add a per-image PSNR-HVS-M stop (--stop psnrhvsm --hvsm-thr T).

Default behaviour (--stop psnr_y) is unchanged, so earlier runs stay reproducible.
With --stop psnrhvsm (corrected mode only): after every update, each still-active image is scored with the
psnr_hvsm torch backend on its 8-bit version exactly as protect.py saves it (floor(x*255), luma
Y = 0.299R + 0.587G + 0.114B, same as metrics.py). An image whose score would fall below T keeps its
previous state and is frozen, so every saved image has PSNR-HVS-M >= T.

  python patch_protect_hvsm.py            # in ~/PRISMA/prisma_rerun
"""
import py_compile
import shutil
import sys

F = 'protect.py'
src = open(F).read()
if "--stop" in src:
    sys.exit('protect.py already has --stop; nothing to do')
shutil.copy(F, F + '.bak_hvsm')

R = [
    # 1. CLI
    ("    ap.add_argument('--psnr-thr', type=float, default=40.5, help='luma PSNR stopping threshold (dB)')\n",
     "    ap.add_argument('--psnr-thr', type=float, default=40.5, help='luma PSNR stopping threshold (dB)')\n"
     "    ap.add_argument('--stop', choices=['psnr_y', 'psnrhvsm'], default='psnr_y',\n"
     "                    help='per-image stop: luma PSNR (default, as before) or PSNR-HVS-M (corrected mode only)')\n"
     "    ap.add_argument('--hvsm-thr', type=float, default=35.8, help='PSNR-HVS-M floor (dB) for --stop psnrhvsm')\n"),
    # 2. helpers
    ("    dev = torch.device(a.device)\n    seed_all(a.seed)\n",
     "    dev = torch.device(a.device)\n    seed_all(a.seed)\n"
     "    use_hvsm = a.stop == 'psnrhvsm'\n"
     "    if use_hvsm and pub:\n"
     "        raise SystemExit('--stop psnrhvsm is only for --mode corrected')\n"
     "    if use_hvsm:\n"
     "        from psnr_hvsm.torch import psnr_hvs_hvsm as _hvsm_pt\n"
     "    _yw = torch.tensor([0.299, 0.587, 0.114], dtype=torch.float64, device=dev)\n"
     "\n"
     "    def luma8(t):  # (N,3,H,W) float in [0,1] -> luma of the 8-bit image protect.py saves (floor, as astype(uint8))\n"
     "        q = torch.floor(t.detach().clamp(0, 1).double() * 255) / 255\n"
     "        return q.permute(0, 2, 3, 1) @ _yw\n"
     "\n"
     "    def hvsm(ya, yb):  # per-image PSNR-HVS-M, identical to metrics.py (checked with check_hvsm.py)\n"
     "        h, w = ya.shape[-2] // 8 * 8, ya.shape[-1] // 8 * 8\n"
     "        return _hvsm_pt(ya[..., :h, :w], yb[..., :h, :w], batch=True)[1]\n"),
    # 3. csv header
    ("    wr.writerow(['path', 'class', 'steps', 'psnr_y_final', 'cos_final'])\n",
     "    wr.writerow(['path', 'class', 'steps', 'psnr_y_final', 'cos_final', 'psnr_hvsm_final'])\n"),
    # 4. per-batch state
    ("        psnr0 = psnr_y(x0, x0).mean()\n",
     "        psnr0 = psnr_y(x0, x0).mean()\n"
     "        hv_last = torch.full((n,), 100.0, device=dev, dtype=torch.float64)\n"
     "        y0 = luma8(x0) if use_hvsm else None\n"),
    # 5. the stop
    ("            new = torch.clamp(x0 + torch.clamp(adv.detach() + a.alpha * mom - x0, -a.eps, a.eps), 0, 1)\n"
     "            m = active.view(-1, 1, 1, 1)\n",
     "            new = torch.clamp(x0 + torch.clamp(adv.detach() + a.alpha * mom - x0, -a.eps, a.eps), 0, 1)\n"
     "            if use_hvsm:\n"
     "                ok = torch.zeros_like(active)\n"
     "                idx = active.nonzero().flatten()\n"
     "                if len(idx):\n"
     "                    hv = hvsm(luma8(new[idx]), y0[idx])\n"
     "                    good = hv >= a.hvsm_thr\n"
     "                    ok[idx] = good\n"
     "                    hv_last[idx] = torch.where(good, hv, hv_last[idx])\n"
     "                adv = torch.where(ok.view(-1, 1, 1, 1), new, adv.detach())\n"
     "                steps += ok.long()\n"
     "                active &= ok\n"
     "                if not active.any():\n"
     "                    break\n"
     "                continue\n"
     "            m = active.view(-1, 1, 1, 1)\n"),
    # 6. csv row
    ("            wr.writerow([p, c, steps[k].item(), round(fin[k].item(), 3), round(cos[k].item(), 4)])\n",
     "            wr.writerow([p, c, steps[k].item(), round(fin[k].item(), 3), round(cos[k].item(), 4),\n"
     "                         round(hv_last[k].item(), 3) if use_hvsm else ''])\n"),
    # 7. progress line
    ("        print(f'batch {bi + 1}/{len(batches)}  steps {steps.max().item()}  psnr_y {fin.mean():.2f}  '\n",
     "        print(f'batch {bi + 1}/{len(batches)}  steps {steps.max().item()}  psnr_y {fin.mean():.2f}  '\n"
     "              + (f'psnr_hvsm min {hv_last.min():.2f} mean {hv_last.mean():.2f}  ' if use_hvsm else '') +\n"
     "              f''\n"),
]
for old, new in R:
    k = src.count(old)
    if k != 1:
        shutil.copy(F + '.bak_hvsm', F)
        sys.exit(f'PATCH FAILED (found {k}x, file restored):\n{old}')
    src = src.replace(old, new)
open(F, 'w').write(src)
try:
    py_compile.compile(F, doraise=True)
except py_compile.PyCompileError as e:
    shutil.copy(F + '.bak_hvsm', F)
    sys.exit(f'PATCH FAILED to compile (file restored): {e}')
print('PATCH OK: protect.py now accepts --stop psnrhvsm --hvsm-thr T (backup: protect.py.bak_hvsm)')
