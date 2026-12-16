"""Train a face-recognition classifier and evaluate it on probe sets.

Same protocol as the original FR_Train.ipynb: ImageNet-pretrained backbone, Resize(224)+ToTensor,
Adam lr 1e-4, batch 16, cross-entropy, StepLR(20, 0.001). Early stopping now uses the VALIDATION
loss with patience 3 (the paper states this; the old notebook used the training loss) and the best
validation checkpoint is kept.

Example:
  python train_fr.py --train D/train --val D/val --probe clean=CLEAN/test --arch convnext_base --out runs/x
"""
import argparse
import copy
import json
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from common import build_model, image_folder, seed_all


def evaluate(model, loader, device, subset_idx=None):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    crit = nn.CrossEntropyLoss(reduction='sum')
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            out = model(x)
            loss_sum += crit(out, y).item()
            pred = out.argmax(1)
            if subset_idx is not None:
                keep = torch.isin(y, subset_idx)
                correct += (pred[keep] == y[keep]).sum().item()
                total += keep.sum().item()
            else:
                correct += (pred == y).sum().item()
                total += y.numel()
    return (100.0 * correct / total if total else float('nan')), loss_sum, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', required=True)
    ap.add_argument('--val', required=True)
    ap.add_argument('--probe', action='append', default=[], help='name=dir, repeatable')
    ap.add_argument('--subset', default=None, help='text file with class names (e.g. minors) for subset accuracy')
    ap.add_argument('--arch', default='convnext_base')
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=1000)
    ap.add_argument('--patience', type=int, default=3)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--img-size', type=int, default=224, help='input size; use 160 for facenet_ir')
    # optional recipe knobs (defaults reproduce the CNN runs exactly); used for the ViT re-run
    ap.add_argument('--weights', default=None, help="set 'swag' to use SWAG-pretrained ViT weights")
    ap.add_argument('--weight-decay', type=float, default=0.0)
    ap.add_argument('--label-smoothing', type=float, default=0.0)
    ap.add_argument('--warmup', type=int, default=0, help='linear LR warmup epochs')
    ap.add_argument('--min-epochs', type=int, default=0, help='do not early-stop before this epoch')
    ap.add_argument('--cosine', action='store_true', help='warmup + cosine LR instead of StepLR')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    seed_all(a.seed)
    dev = torch.device(a.device)

    tr, va = image_folder(a.train, a.img_size), image_folder(a.val, a.img_size)
    assert tr.classes == va.classes, 'train/val class lists differ'
    probes = {}
    for p in a.probe:
        name, d = p.split('=', 1)
        probes[name] = image_folder(d, a.img_size)
        assert probes[name].classes == tr.classes, f'probe {name} class list differs'
    subset_idx = None
    if a.subset:
        names = [l.strip() for l in open(a.subset) if l.strip()]
        missing = [n for n in names if n not in tr.class_to_idx]
        assert not missing, f'subset names not found: {missing[:5]}'
        subset_idx = torch.tensor([tr.class_to_idx[n] for n in names], device=dev)

    g = torch.Generator().manual_seed(a.seed)
    tl = DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=a.workers, pin_memory=True, generator=g)
    vl = DataLoader(va, batch_size=64, shuffle=False, num_workers=a.workers, pin_memory=True)

    model = build_model(a.arch, len(tr.classes), weights_name=a.weights).to(dev)
    if a.weight_decay > 0:
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    if a.cosine:
        import math as _m
        def lr_lambda(ep):  # ep is 0-indexed epoch count completed
            if ep < a.warmup:
                return (ep + 1) / max(1, a.warmup)
            prog = (ep - a.warmup) / max(1, a.epochs - a.warmup)
            return 0.5 * (1 + _m.cos(_m.pi * min(1.0, prog)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    else:
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=20, gamma=0.001)
    crit = nn.CrossEntropyLoss(label_smoothing=a.label_smoothing)

    best, best_state, bad, log, start_ep = float('inf'), None, 0, [], 1
    ckpt_path = os.path.join(a.out, 'ckpt.pt')
    # RESUME from the last saved epoch if an unfinished checkpoint exists
    if os.path.exists(ckpt_path) and not os.path.exists(os.path.join(a.out, 'model.pt')):
        ck = torch.load(ckpt_path, map_location=dev)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        best, bad, best_state, log, start_ep = ck['best'], ck['bad'], ck['best_state'], ck['log'], ck['epoch'] + 1
        print(f'resuming {a.arch} from epoch {start_ep} (best val_loss {best:.4f})', flush=True)
    t0 = time.time()
    stop = False
    for ep in range(start_ep, a.epochs + 1):
        model.train()
        run = 0.0
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            run += loss.item() * x.size(0)
        sched.step()
        vacc, vloss, n = evaluate(model, vl, dev)
        vloss /= n
        log.append({'epoch': ep, 'train_loss': run / len(tr), 'val_loss': vloss, 'val_acc': vacc})
        print(f'{a.arch} ' + json.dumps(log[-1]), flush=True)
        if vloss < best:
            best, bad, best_state = vloss, 0, copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= a.patience and ep >= a.min_epochs:
                stop = True
        # checkpoint every epoch (atomic: write tmp then rename) so a kill loses at most one epoch
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                    'best': best, 'bad': bad, 'best_state': best_state, 'log': log, 'epoch': ep}, ckpt_path + '.tmp')
        os.replace(ckpt_path + '.tmp', ckpt_path)
        if stop:
            break
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), os.path.join(a.out, 'model.pt'))
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)  # finished: drop the resume checkpoint

    res = {'arch': a.arch, 'train': a.train, 'val': a.val, 'epochs_run': len(log),
           'train_minutes': (time.time() - t0) / 60, 'log': log}
    res['val_acc'], _, res['val_n'] = evaluate(model, vl, dev)
    if subset_idx is not None:
        res['val_acc_subset'], _, res['val_n_subset'] = evaluate(model, vl, dev, subset_idx)
    for name, ds in probes.items():
        pl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=a.workers, pin_memory=True)
        res[f'{name}_acc'], _, res[f'{name}_n'] = evaluate(model, pl, dev)
        if subset_idx is not None:
            res[f'{name}_acc_subset'], _, res[f'{name}_n_subset'] = evaluate(model, pl, dev, subset_idx)
    json.dump(res, open(os.path.join(a.out, 'results.json'), 'w'), indent=1)
    print({k: v for k, v in res.items() if k != 'log'})


if __name__ == '__main__':
    main()
