"""Build the 'minors' and 'leakage-fraction' training scenarios with symlinks (no file copies).

minors:   train = adults(clean) + minors(protected);  val/test = clean (minors accuracy via --subset).
fraction: like minors, but a fraction f of each minor's protected training images are replaced by
          their clean versions (data-leakage experiment, Table 3).

  python build_scenario.py --mode minors --clean DATA --prot runs/prot_corrected --minors minors.txt --out SC/minors
  python build_scenario.py --mode fraction --frac 0.15 --clean DATA --prot runs/prot_corrected --minors minors.txt --out SC/f15
"""
import argparse
import os

from common import IMG_EXT


def link_dir(src, dst):
    os.makedirs(dst, exist_ok=True)
    for f in sorted(os.listdir(src)):
        if f.lower().endswith(IMG_EXT):
            d = os.path.join(dst, f)
            if not os.path.lexists(d):
                os.symlink(os.path.abspath(os.path.join(src, f)), d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['minors', 'fraction'], required=True)
    ap.add_argument('--clean', required=True)
    ap.add_argument('--prot', required=True, help='protected set root (has train/ val/)')
    ap.add_argument('--minors', required=True)
    ap.add_argument('--frac', type=float, default=0.0, help='fraction of each minor\'s protected train imgs replaced by clean')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default=None, help='ignored (CPU-only); accepted so the driver may pass it')
    a = ap.parse_args()

    import random
    rng = random.Random(a.seed)
    minors = {l.strip() for l in open(a.minors) if l.strip()}

    # val and test are always the clean versions
    for split in ('val', 'test'):
        for cls in sorted(os.listdir(os.path.join(a.clean, split))):
            if os.path.isdir(os.path.join(a.clean, split, cls)):
                link_dir(os.path.join(a.clean, split, cls), os.path.join(a.out, split, cls))

    # train: adults clean, minors protected (with optional clean leakage)
    for cls in sorted(os.listdir(os.path.join(a.clean, 'train'))):
        csrc = os.path.join(a.clean, 'train', cls)
        if not os.path.isdir(csrc):
            continue
        dst = os.path.join(a.out, 'train', cls)
        if cls not in minors:
            link_dir(csrc, dst)
            continue
        psrc = os.path.join(a.prot, 'train', cls)
        prot_files = sorted(f for f in os.listdir(psrc) if f.lower().endswith(IMG_EXT))
        n_clean = int(round(a.frac * len(prot_files)))
        leaked = set(rng.sample(prot_files, n_clean)) if n_clean else set()
        os.makedirs(dst, exist_ok=True)
        for f in prot_files:
            stem = os.path.splitext(f)[0]
            if f in leaked:  # use the clean original (match by stem, any extension)
                for ext in IMG_EXT:
                    c = os.path.join(csrc, stem + ext)
                    if os.path.exists(c):
                        os.symlink(os.path.abspath(c), os.path.join(dst, stem + ext))
                        break
            else:
                os.symlink(os.path.abspath(os.path.join(psrc, f)), os.path.join(dst, f))
    # report
    import json
    counts = {s: sum(len(os.listdir(os.path.join(a.out, s, c))) for c in os.listdir(os.path.join(a.out, s)))
              for s in ('train', 'val', 'test')}
    print(f'{a.mode} frac={a.frac}: {counts}')


if __name__ == '__main__':
    main()
