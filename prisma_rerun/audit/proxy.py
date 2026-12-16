"""Transfer proxy for protected images, without training victims (read only on the protected sets).

For every protected set and every CLEAN-trained model (ConvNeXt surrogate = white-box; ResNet101, VGG16,
EfficientNet-B0, MobileNetV3-L, DINOv2 = transfer), on the same fixed subset of training images:
  own   = % of protected images still classified as their true identity      (lower = stronger)
  tgt   = % classified as one of the identity's Stage-1 target classes      (higher = stronger)
  marg  = mean (logit true - best other logit)                               (lower = stronger)
plus, in the surrogate: cos = cosine between pooled features (no augmentation) and the class target;
plus image change vs the original: mse (RGB), mse_y (luma), 8-bit levels.
Usage: proxy.py --code C --data D --subset subset.txt --runs R --out OUTDIR name=protdir ...  ('clean' = originals); one JSON per set"""
import argparse, json, os, sys
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument('--code', required=True); ap.add_argument('--data', required=True); ap.add_argument('--subset', required=True)
ap.add_argument('--runs', required=True); ap.add_argument('--out', required=True); ap.add_argument('--device', default='cuda:0')
ap.add_argument('sets', nargs='+')
a = ap.parse_args()
sys.path.insert(0, a.code)
import torch, torch.nn.functional as F
from PIL import Image
import common
R, D, dev = a.runs, a.data, a.device
classes = common.image_folder(f'{D}/train').classes; idx = {c: i for i, c in enumerate(classes)}
items = [l.strip().split('/', 1) for l in open(a.subset) if l.strip()]
tj = json.load(open(f'{R}/targets_ntic2.json'))['target_classes']
tg = torch.load(f'{R}/targets_ntic2.pth', map_location='cpu')
MODELS = [('convnext_base', f'{R}/surrogate'), ('resnet101', f'{R}/victim_clean_resnet101'), ('vgg16', f'{R}/victim_clean_vgg16'),
          ('efficientnet_b0', f'{R}/victim_clean_efficientnet_b0'), ('mobilenet_v3_large', f'{R}/victim_clean_mobilenet_v3_large'),
          ('dinov2_vitb14', f'{R}/victim_clean_dinov2_vitb14')]
models = {}
for arch, d in MODELS:
    m = common.build_model(arch, len(classes), pretrained=False)
    m.load_state_dict(torch.load(f'{d}/model.pt', map_location='cpu')); models[arch] = m.to(dev).eval()
    print(f'loaded {arch} from {d}', flush=True)
YW = np.array([0.299, 0.587, 0.114])
os.makedirs(a.out, exist_ok=True)
for spec in a.sets:
    name, d = spec.split('=', 1)
    of = os.path.join(a.out, f'{name}.json')
    if os.path.isfile(of): print(f'[skip] {name}'); continue
    paths, keep = [], []
    for c, f in items:
        p = f'{D}/train/{c}/{f}' if name == 'clean' else os.path.join(d, c, os.path.splitext(f)[0] + '.png')
        if os.path.isfile(p): paths.append((p, c, f))
    if len(paths) < len(items):
        print(f'!! {name}: only {len(paths)}/{len(items)} images in {d}', flush=True)
        if not paths: continue
    res = {arch: dict(own=0, tgt=0, marg=0.0) for arch in models}; cos, mse, msey = [], [], []
    for i in range(0, len(paths), 32):
        ch = paths[i:i + 32]
        ims = [Image.open(p).convert('RGB') for p, _, _ in ch]
        x = torch.stack([common.EVAL_TF(im) for im in ims]).to(dev)
        y = torch.tensor([idx[c] for _, c, _ in ch], device=dev)
        with torch.no_grad():
            for arch, m in models.items():
                lo = m(x).float(); pr = lo.argmax(1)
                res[arch]['own'] += int((pr == y).sum())
                res[arch]['tgt'] += sum(classes[k] in tj[c] for k, (_, c, _) in zip(pr.tolist(), ch))
                tl = lo.gather(1, y[:, None]).squeeze(1); lo2 = lo.clone(); lo2[torch.arange(len(y)), y] = -1e9
                res[arch]['marg'] += float((tl - lo2.max(1).values).sum())
            f = F.normalize(common.gap_features(models['convnext_base'], x).float(), dim=1)
            t = F.normalize(torch.stack([tg[c].float() for _, c, _ in ch]).to(dev), dim=1)
            cos += (f * t).sum(1).tolist()
        for im, (p, c, fn) in zip(ims, ch):
            z = np.asarray(im).astype(np.float64); xo = np.asarray(Image.open(f'{D}/train/{c}/{fn}').convert('RGB')).astype(np.float64)
            dd = z - xo; mse.append(float((dd ** 2).mean())); msey.append(float(((dd @ YW) ** 2).mean()))
        print(f'  [{name}] {min(i + 32, len(paths))}/{len(paths)}', flush=True)
    n = len(paths)
    out = dict(dir=d, n=n, cos=float(np.mean(cos)), mse=float(np.mean(mse)), mse_y=float(np.mean(msey)))
    for arch in models:
        out[arch] = dict(own=100 * res[arch]['own'] / n, tgt=100 * res[arch]['tgt'] / n, marg=res[arch]['marg'] / n)
    tr = [k for k in models if k != 'convnext_base']
    out['transfer_own_mean'] = float(np.mean([out[k]['own'] for k in tr]))
    out['transfer_tgt_mean'] = float(np.mean([out[k]['tgt'] for k in tr]))
    json.dump(out, open(of + '.tmp', 'w'), indent=1); os.replace(of + '.tmp', of)
    print(f"{name:26s} n={n} own: " + ' '.join(f"{k[:5]} {out[k]['own']:5.1f}" for k in models) +
          f"  | transfer own {out['transfer_own_mean']:5.1f} tgt {out['transfer_tgt_mean']:5.1f}  cos {out['cos']:.3f}  mse {out['mse']:.2f} y {out['mse_y']:.2f}", flush=True)
print('PROXY DONE ->', a.out)
