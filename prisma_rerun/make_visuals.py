"""Visual comparison figure for the revision (replaces Figure 4): same faces, original and each method,
plus the amplified difference to the original, so the perturbation pattern of each method is visible.

Rows: Original, PRISMA, LowKey, Fawkes; then x10-amplified |difference| rows.
Images are taken from the training set at native resolution, cropped to the central face region.

  python make_visuals.py --out ~/PRISMA/runs/figures/visual_comparison.pdf
"""
import argparse
import os
import random

import numpy as np
from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = os.path.expanduser('~/PRISMA/runs')
D = os.path.expanduser('~/PRISMA/PRISMA_data/train')


def load(p):
    return np.asarray(Image.open(p).convert('RGB')).astype(np.float32) / 255


_MET = {}


def metrics_for(d, c, st):
    """Per-image quality of protected image d/c/st.png from <d>/../metrics_train.json (as reported in the paper)."""
    root = os.path.dirname(os.path.normpath(d))
    if root not in _MET:
        f = os.path.join(root, 'metrics_train.json')
        if not os.path.exists(f):
            f = os.path.join(os.path.normpath(d), 'metrics.json')
        try:
            import json
            pi = json.load(open(f))['per_image']
            _MET[root] = {'/'.join(k.split('/')[-2:]): v for k, v in pi.items()}
        except Exception:
            _MET[root] = {}
    return _MET[root].get(f'{c}/{st}.png')


def label(m):
    return '' if m is None else (f"PSNR-HVS-M {m['psnr_hvsm']:.1f} dB\nSSIM {m['ssim']:.3f}  LPIPS {m.get('lpips', float('nan')):.3f}")


def crop(a, frac):
    h, w = a.shape[:2]; ch, cw = int(h * frac), int(w * frac)
    return a[(h - ch) // 2:(h + ch) // 2, (w - cw) // 2:(w + cw) // 2]


def main():
    global D
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=5)
    ap.add_argument('--crop', type=float, default=0.6)
    ap.add_argument('--amp', type=float, default=10.0)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--files', nargs='*', default=None, help='class/stem pairs to use instead of a random pick')
    ap.add_argument('--sheet', type=int, default=0, help='make a contact sheet of the N sharpest identities instead')
    ap.add_argument('--src', default=D, help='folder of the original images')
    ap.add_argument('--row', action='append', default=None, help='Label=dir of protected images (repeatable); default: the three methods')
    ap.add_argument('--no-diff', action='store_true', help='omit the amplified-difference rows')
    ap.add_argument('--diff-only', action='store_true', help='only the amplified-difference rows')
    ap.add_argument('--closeup', action='store_true', help='one face: per method, full image | eye-region zoom | x amp difference of the zoom')
    ap.add_argument('--zoom', default='0.2,0.28,0.8,0.55', help='zoom box x0,y0,x1,y1 as fractions of the image')
    ap.add_argument('--dpi', type=int, default=200)
    ap.add_argument('--heatmap', action='store_true', help='per method: change magnitude (8-bit units) over the grayscale original, one fixed scale')
    ap.add_argument('--vmax', type=float, default=20.0, help='heatmap colour cap in 8-bit units, same for all methods')
    ap.add_argument('--annotate', action='store_true', help='print each tile\'s own PSNR-HVS-M/SSIM/LPIPS under it (off by default)')
    ap.add_argument('--map', choices=['pixel', 'ssim', 'lpips'], default='pixel',
                    help='heatmap quantity: pixel change (8-bit levels), 1-SSIM local structural change, or LPIPS spatial perceptual distance')
    ap.add_argument('--min', type=float, default=0.0, help='heatmap: changes below this many 8-bit levels are not drawn (original shows)')
    ap.add_argument('--no-orig', action='store_true', help='heatmap: omit the original row')
    ap.add_argument('--alpha', type=float, default=0.45, help='heatmap: opacity of the noise colour inside the noise mask')
    ap.add_argument('--cblabel', default='less noise \u2192 more noise', help='short label under the colourbar')
    ap.add_argument('--faded', action='store_true', help='heatmap over a faded grayscale original (default: the original in colour)')
    ap.add_argument('--block', type=int, default=4, help='heatmap: RMS of the change over block x block pixels (consistent with MSE)')
    ap.add_argument('--top', type=int, default=0, help='use the sharpest image of each of the N sharpest identities (>=1024 px)')
    a = ap.parse_args()
    methods = [('PRISMA', f'{R}/prot_hvsm/train'), ('LowKey', f'{R}/prot_lowkey/train'),
               ('Fawkes', f'{R}/prot_fawkes_mid/train')]
    if a.row:
        methods = [tuple(x.split('=', 1)) for x in a.row]
    D = a.src

    cands = []
    for c in sorted(d for d in os.listdir(D) if os.path.isdir(os.path.join(D, d))):
        for f in sorted(os.listdir(os.path.join(D, c))):
            st = os.path.splitext(f)[0]
            if all(os.path.exists(os.path.join(m, c, st + '.png')) for _, m in methods):
                cands.append((c, f, st))
    if a.sheet:
        import cv2
        minors = {l.strip() for l in open(os.path.expanduser('~/PRISMA/minors.txt')) if l.strip()}
        best = {}
        for k, (c, f, st) in enumerate(cands, 1):
            g = cv2.imread(os.path.join(D, c, f), cv2.IMREAD_GRAYSCALE)
            sh = cv2.Laplacian(g, cv2.CV_64F).var() if g is not None and min(g.shape) >= 512 else -1
            if sh > best.get(c, (-1,))[0]:
                best[c] = (sh, f, st)
            if k % 500 == 0:
                print(f'  sharpness {k}/{len(cands)}', flush=True)
        top = sorted(best.items(), key=lambda kv: -kv[1][0])[:a.sheet]
        cols = 10; rows_ = (len(top) + cols - 1) // cols
        fig, ax = plt.subplots(rows_, cols, figsize=(2.0 * cols, 2.3 * rows_))
        for i, axx in enumerate(ax.flat):
            axx.axis('off')
            if i < len(top):
                c, (sh, f, st) = top[i]
                axx.imshow(load(os.path.join(D, c, f)))
                axx.set_title(f"{'[minor] ' if c in minors else ''}{c}\n{st}  sharp {sh:.0f}", fontsize=6)
        plt.tight_layout(); os.makedirs(os.path.dirname(a.out), exist_ok=True)
        out = a.out.replace('.pdf', '_candidates.png'); plt.savefig(out, dpi=90); print('saved', out)
        return
    if a.files:
        import cv2
        picked = []
        for w in a.files:
            name, stem = w.rsplit('/', 1)
            opts = [x for x in cands if x[0] == name and (stem == '*' or x[2] == stem)]
            if not opts:
                print(f'!! not found: {w}'); continue
            if stem == '*':
                def sharp(x):
                    g = cv2.imread(os.path.join(D, x[0], x[1]), cv2.IMREAD_GRAYSCALE)
                    return cv2.Laplacian(g, cv2.CV_64F).var() if g is not None and min(g.shape) >= 1024 else -1
                opts = [max(opts, key=sharp)]
            picked.append(opts[0])
        cands = picked
    elif a.top:
        import cv2
        best = {}
        for k, (c, f, st) in enumerate(cands, 1):
            g = cv2.imread(os.path.join(D, c, f), cv2.IMREAD_GRAYSCALE)
            sh = cv2.Laplacian(g, cv2.CV_64F).var() if g is not None and min(g.shape) >= 1024 else -1
            if sh > best.get(c, (-1,))[0]:
                best[c] = (sh, (c, f, st))
            if k % 1000 == 0:
                print(f'  sharpness {k}/{len(cands)}', flush=True)
        cands = [v[1] for _, v in sorted(best.items(), key=lambda kv: -kv[1][0])[:a.top]]
    else:
        random.Random(a.seed).shuffle(cands); cands = cands[:a.n]
    print('images:', [f'{c}/{st}' for c, _, st in cands])

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    if a.closeup:
        c, f, st = cands[0]
        x = load(os.path.join(D, c, f)); h, w = x.shape[:2]
        x0, y0, x1, y1 = [float(v) for v in a.zoom.split(',')]
        box = lambda t: t[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        rowsc = [('Original', x)] + [(m, load(os.path.join(d, c, st + '.png'))) for m, d in methods]
        fig, ax = plt.subplots(len(rowsc), 3, figsize=(9, 2.6 * len(rowsc)), squeeze=False,
                               gridspec_kw={'width_ratios': [1, 2.2, 2.2]})
        for i, (m, t) in enumerate(rowsc):
            tiles = [t, box(t), np.clip(np.abs(box(t) - box(x)) * a.amp, 0, 1)]
            for k, tt in enumerate(tiles):
                ax[i, k].imshow(tt); ax[i, k].set_xticks([]); ax[i, k].set_yticks([])
            ax[i, 0].set_ylabel(m, fontsize=9)
        for k, title in enumerate(['full image', 'zoom (eye region)', f'|difference| x{a.amp:g} (zoom)']):
            ax[0, k].set_title(title, fontsize=9)
        plt.tight_layout(); plt.savefig(a.out, dpi=a.dpi); plt.savefig(a.out.replace('.pdf', '.png'), dpi=a.dpi)
        print('saved', a.out); return

    if a.heatmap:
        from matplotlib import cm
        from matplotlib.colors import Normalize
        cmap = matplotlib.colormaps['RdYlGn_r']; norm = Normalize(a.min, a.vmax)
        o = 0 if a.no_orig else 1
        fig, ax = plt.subplots(len(methods) + o, len(cands), figsize=(2.2 * len(cands), (2.6 if a.annotate else 2.25) * (len(methods) + o) + 0.6), squeeze=False)
        for j, (c, f, st) in enumerate(cands):
            x = load(os.path.join(D, c, f)); g = crop(x @ np.array([0.299, 0.587, 0.114]), a.crop)
            if o:
                ax[0, j].imshow(crop(x, a.crop)); ax[0, j].set_xticks([]); ax[0, j].set_yticks([])
                if j == 0:
                    ax[0, j].set_ylabel('Original', fontsize=16, fontweight='bold')
            for i0, (m, d) in enumerate(methods):
                i = i0 + o
                z = load(os.path.join(d, c, st + '.png'))
                if a.map == 'ssim':
                    from skimage.metrics import structural_similarity
                    _, S = structural_similarity(x, z, channel_axis=2, data_range=1.0, full=True)
                    pmag = crop(np.clip(1 - S.mean(axis=2), 0, None), a.crop)
                elif a.map == 'lpips':
                    import lpips, torch
                    global _LP
                    if '_LP' not in globals():
                        _LP = lpips.LPIPS(net='alex', spatial=True, verbose=False).eval()
                    t_ = lambda v: torch.from_numpy(v).permute(2, 0, 1)[None].float() * 2 - 1
                    with torch.no_grad():
                        pmag = crop(_LP(t_(x), t_(z))[0, 0].numpy(), a.crop)
                else:
                    dm = (np.abs(z - x).max(axis=2) * 255) ** 2
                    b = a.block; H, W = (dm.shape[0] // b) * b, (dm.shape[1] // b) * b
                    rms = np.sqrt(dm[:H, :W].reshape(H // b, b, W // b, b).mean(axis=(1, 3)))
                    pmag = crop(np.repeat(np.repeat(rms, b, 0), b, 1), a.crop)
                # compose at full resolution: pixels outside the noise mask are copied from the original unchanged;
                # inside the mask the noise colour is blended onto the original
                base = crop(x, a.crop)[:pmag.shape[0], :pmag.shape[1]].copy()
                mask = pmag >= a.min
                col = cmap(norm(pmag))[..., :3]
                out = base.copy()
                out[mask] = (1 - a.alpha) * base[mask] + a.alpha * col[mask]
                if a.annotate:
                    ax[i, j].set_xlabel(label(metrics_for(d, c, st)), fontsize=6)
                ax[i, j].imshow(np.clip(out, 0, 1)); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
                if j == 0:
                    ax[i, j].set_ylabel(m, fontsize=16, fontweight='bold')
        sm = cm.ScalarMappable(norm=norm, cmap=cmap)
        plt.tight_layout(rect=(0, 0.14, 1, 1))
        cax = fig.add_axes([0.15, 0.065, 0.7, 0.036])
        cb = fig.colorbar(sm, cax=cax, orientation='horizontal')
        tk = np.linspace(a.min, a.vmax, 6)
        if a.cblabel:
            cb.set_label(a.cblabel, fontsize=16)
        cb.set_ticks(list(tk))
        cb.set_ticklabels([f'{v:g}' for v in tk[:-1]] + [f'\u2265{a.vmax:g}'])
        cb.ax.tick_params(labelsize=14)
        plt.savefig(a.out, dpi=a.dpi, bbox_inches='tight', pad_inches=0.05); print('saved', a.out); return

    show_orig = not a.diff_only
    rows = int(show_orig) + len(methods) * (0 if a.no_diff else 1) + (0 if a.diff_only else len(methods))
    fig, ax = plt.subplots(rows, len(cands), figsize=(2.2 * len(cands), (2.55 if a.annotate else 2.25) * rows), squeeze=False)
    names = (['Original'] if show_orig else []) + ([] if a.diff_only else [m for m, _ in methods]) + \
            ([] if a.no_diff else [f'{m}: |diff| x{a.amp:g}' for m, _ in methods])
    for j, (c, f, st) in enumerate(cands):
        x = load(os.path.join(D, c, f))
        prot = [load(os.path.join(m, c, st + '.png')) for _, m in methods]
        tiles = ([x] if show_orig else []) + ([] if a.diff_only else prot) + \
                ([] if a.no_diff else [np.clip(np.abs(p - x) * a.amp, 0, 1) for p in prot])
        for i, t in enumerate(tiles):
            ax[i, j].imshow(crop(t, a.crop)); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            k = i - (1 if show_orig else 0)
            if a.annotate and not a.diff_only and 0 <= k < len(methods):
                ax[i, j].set_xlabel(label(metrics_for(methods[k][1], c, st)), fontsize=6)
            if j == 0:
                ax[i, j].set_ylabel(names[i], fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(a.out, dpi=a.dpi); plt.savefig(a.out.replace('.pdf', '.png'), dpi=a.dpi)
    print('saved', a.out)


if __name__ == '__main__':
    main()
