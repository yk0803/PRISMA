import os, json, math, time, torch
from torch.utils.data import DataLoader, Subset
from common import build_model, image_folder
H = os.path.expanduser('~/PRISMA'); R = f'{H}/runs'; dev = 'cuda:1'
A = ['convnext_base', 'resnet101', 'vgg16', 'efficientnet_b0', 'mobilenet_v3_large']
minors = {l.strip() for l in open(f'{H}/minors.txt') if l.strip()}
key = lambda p: (os.path.basename(os.path.dirname(p)), os.path.splitext(os.path.basename(p))[0])

def probes(root):
    ds = image_folder(root, 224)
    idx = {key(p): i for i, (p, y) in enumerate(ds.samples) if ds.classes[y] in minors}
    return ds, idx

def correct(m, cls, ds, keys, idx, tag):
    sel = [idx[k] for k in keys]; preds = []
    dl = DataLoader(Subset(ds, sel), batch_size=16, num_workers=4, multiprocessing_context='fork')
    with torch.no_grad():
        for b, (x, _) in enumerate(dl, 1):
            preds += m(x.to(dev)).argmax(1).cpu().tolist(); print(f'    {tag}: batch {b}/{len(dl)}', flush=True)
    return [cls[p] == k[0] for p, k in zip(preds, keys)]

def mcnemar(clean, rev):
    b = sum(c and not r for c, r in zip(clean, rev)); c = sum(r and not c_ for c_, r in zip(clean, rev)); n = b + c
    pmf = lambda k: math.comb(n, k) / 2**n
    two = 1.0 if n == 0 else min(1.0, 2 * sum(pmf(k) for k in range(min(b, c) + 1)))
    one = 1.0 if n == 0 else sum(pmf(k) for k in range(c, n + 1))   # H1: reverse > clean
    return b, c, two, one

if __name__ == '__main__':
    print('indexing probes ...', flush=True)
    cds, cidx = probes(f'{H}/PRISMA_data/test'); rds, ridx = probes(f'{R}/reverse_lowkey_minors/test')
    keys = sorted(set(cidx) & set(ridx))
    print(f'clean minor probes {len(cidx)} | reverse {len(ridx)} | paired {len(keys)}', flush=True)
    out = {'keys': keys}
    for a in A:
        t0 = time.time(); d = f'{R}/victim_lowkey_minors_{a}'
        try: ref = json.load(open(f'{d}/results.json'))['train']
        except Exception: ref = f'{R}/scenario/minors_lowkey/train'
        cls = sorted(e.name for e in os.scandir(ref) if e.is_dir())
        print(f'== {a}: loading (ref={ref}, {len(cls)} cls)', flush=True)
        m = build_model(a, len(cls), pretrained=False)
        m.load_state_dict(torch.load(f'{d}/model.pt', map_location='cpu')); m.to(dev).eval()
        cl = correct(m, cls, cds, keys, cidx, 'clean'); rv = correct(m, cls, rds, keys, ridx, 'reverse')
        b, c, two, one = mcnemar(cl, rv); out[a] = {'clean': cl, 'reverse': rv}
        print(f'>> {a}: clean {sum(cl)}/{len(cl)}  reverse {sum(rv)}/{len(rv)}  only-clean={b} only-rev={c}  '
              f'McNemar exact p2={two:.3f} p1(rev>clean)={one:.3f}  [{time.time()-t0:.0f}s]', flush=True)
        del m; torch.cuda.empty_cache()
    json.dump(out, open(f'{R}/mcnemar_lowkey_minors.json', 'w')); print(f'saved {R}/mcnemar_lowkey_minors.json', flush=True)
