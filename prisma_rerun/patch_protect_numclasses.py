"""Patch protect.py: --num-classes K, for a surrogate whose classifier has K outputs != number of targets
(the disjoint-data attacker has CelebA classes; its targets are per probe). Default unchanged.

  python patch_protect_numclasses.py      # in ~/PRISMA/prisma_rerun
"""
import py_compile
import shutil
import sys

F = 'protect.py'
src = open(F).read()
if '--num-classes' in src:
    sys.exit('protect.py already has --num-classes; nothing to do')
shutil.copy(F, F + '.bak_numclasses')
R = [
    ("    ap.add_argument('--psnr-thr', type=float, default=40.5, help='luma PSNR stopping threshold (dB)')\n",
     "    ap.add_argument('--psnr-thr', type=float, default=40.5, help='luma PSNR stopping threshold (dB)')\n"
     "    ap.add_argument('--num-classes', type=int, default=0, help='surrogate classifier size if != number of targets')\n"),
    ("    enc = build_model('convnext_base', len(names), pretrained=False)\n",
     "    enc = build_model('convnext_base', a.num_classes or len(names), pretrained=False)\n"),
]
for old, new in R:
    k = src.count(old)
    if k != 1:
        shutil.copy(F + '.bak_numclasses', F)
        sys.exit(f'PATCH FAILED (found {k}x, file restored):\n{old}')
    src = src.replace(old, new)
open(F, 'w').write(src)
try:
    py_compile.compile(F, doraise=True)
except py_compile.PyCompileError as e:
    shutil.copy(F + '.bak_numclasses', F)
    sys.exit(f'PATCH FAILED to compile (file restored): {e}')
print('PATCH OK: protect.py accepts --num-classes K (backup: protect.py.bak_numclasses)')
