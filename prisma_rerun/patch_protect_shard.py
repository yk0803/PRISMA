#!/usr/bin/env python3
"""Adds --shard i/n to protect.py (process batches i, i+n, ...) and skips batches whose output images
already exist and load, so a killed run resumes and can be split across GPUs."""
import shutil, sys, subprocess
P = 'protect.py'
s = open(P).read()
if "--shard" in s:
    print("protect.py already has --shard: nothing to do"); sys.exit(0)
R = [
    ("    ap.add_argument('--hvsm-thr', type=float, default=35.8, help='PSNR-HVS-M floor (dB) for --stop psnrhvsm')\n",
     "    ap.add_argument('--hvsm-thr', type=float, default=35.8, help='PSNR-HVS-M floor (dB) for --stop psnrhvsm')\n"
     "    ap.add_argument('--shard', default='0/1', help='i/n: process batches i, i+n, ... (resume and split across GPUs)')\n"),
    ("    batches = [v[i:i + a.bs] for v in by_size.values() for i in range(0, len(v), a.bs)]\n",
     "    batches = [v[i:i + a.bs] for v in by_size.values() for i in range(0, len(v), a.bs)]\n"
     "    si, sn = (int(v) for v in a.shard.split('/'))\n"
     "    batches = batches[si::sn]\n"
     "    def outp(p, c):\n"
     "        return os.path.join(a.dst, c, os.path.splitext(os.path.basename(p))[0] + '.png')\n"
     "    def finished(batch):\n"
     "        return all(os.path.isfile(outp(p, c)) and cv2.imread(outp(p, c)) is not None for p, c in batch)\n"
     "    todo = [b for b in batches if not finished(b)]\n"
     "    print(f'shard {si}/{sn}: {len(batches)} batches, {len(batches) - len(todo)} already done, {len(todo)} to do', flush=True)\n"
     "    batches = todo\n"),
    ("    log = open(os.path.join(a.dst, '_protect_log.csv'), 'w', newline='')\n",
     "    log = open(os.path.join(a.dst, '_protect_log.csv' if sn == 1 else f'_protect_log_s{si}of{sn}.csv'), 'a', newline='')\n"),
    ("    with open(os.path.join(a.dst, '_protect_summary.txt'), 'w') as f:\n",
     "    with open(os.path.join(a.dst, '_protect_summary.txt' if sn == 1 else f'_protect_summary_s{si}of{sn}.txt'), 'w') as f:\n"),
]
for old, new in R:
    n = s.count(old)
    if n != 1:
        sys.exit(f"!! FAILED: anchor found {n}x (expected 1): {old.strip()[:80]}")
    s = s.replace(old, new)
shutil.copy(P, P + '.bak_shard')
open(P, 'w').write(s)
if subprocess.run([sys.executable, '-m', 'py_compile', P]).returncode:
    shutil.copy(P + '.bak_shard', P); sys.exit("!! compile failed: protect.py restored")
print("patch OK (backup protect.py.bak_shard), compile OK")
