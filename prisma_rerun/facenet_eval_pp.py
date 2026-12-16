"""Phase G — embedding-based face recognition (FaceNet / InceptionResnetV1, VGGFace2), fixed encoder.

PRISMA was designed against models *trained* on scraped images. This evaluates a different, verification
-style threat an embedding FR poses: the attacker builds a gallery from the scraped (protected) images and
matches a clean probe against it by nearest mean-embedding. Protection = clean probes of an identity fail
to match that identity's protected gallery. Lower recognition rate = better protection.

  python facenet_eval.py --gallery runs/prot_corrected/train --probe DATA/test --subset minors.txt \
      --out runs/facenet/prisma.json --device cuda:0
Run once with --gallery DATA/train for the clean-gallery baseline.
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from common import list_images


class FaceSet(Dataset):
    """160x160 faces with FaceNet's fixed standardization (x-127.5)/128."""
    def __init__(self, items, classes):
        self.items = items
        self.cls_to_idx = {c: i for i, c in enumerate(classes)}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, c = self.items[i]
        im = Image.open(p).convert('RGB').resize((160, 160), Image.BILINEAR)
        x = (torch.from_numpy(np.asarray(im)).float() - 127.5) / 128.0
        return x.permute(2, 0, 1), self.cls_to_idx[c]


@torch.no_grad()
def embed_all(enc, items, classes, dev):
    dl = DataLoader(FaceSet(items, classes), batch_size=64, num_workers=8, pin_memory=True)
    embs, labs = [], []
    for x, y in dl:
        e = enc(x.to(dev))
        embs.append(torch.nn.functional.normalize(e, dim=1).cpu())
        labs.append(y)
    return torch.cat(embs), torch.cat(labs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gallery', required=True, help='dir whose images form the enrolled gallery')
    ap.add_argument('--probe', required=True, help='clean probe dir')
    ap.add_argument('--subset', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    dev = torch.device(a.device)

    from facenet_pytorch import InceptionResnetV1
    enc = InceptionResnetV1(pretrained='vggface2').eval().to(dev)

    classes = sorted({c for _, c in list_images(a.gallery)})
    g_emb, g_lab = embed_all(enc, list_images(a.gallery), classes, dev)
    # class mean embedding (gallery template per identity)
    templates = torch.stack([g_emb[g_lab == i].mean(0) for i in range(len(classes))])
    templates = torch.nn.functional.normalize(templates, dim=1)

    p_items = list_images(a.probe)
    p_emb, p_lab = embed_all(enc, p_items, classes, dev)
    pred = (p_emb @ templates.T).argmax(1)

    acc = 100.0 * (pred == p_lab).float().mean().item()
    res = {'gallery': a.gallery, 'probe': a.probe, 'n': len(p_lab), 'acc': acc}
    if a.subset:
        names = [l.strip() for l in open(a.subset) if l.strip()]
        idx = torch.tensor([classes.index(n) for n in names if n in classes])
        keep = torch.isin(p_lab, idx)
        res['acc_subset'] = 100.0 * (pred[keep] == p_lab[keep]).float().mean().item()
        res['n_subset'] = int(keep.sum())
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, 'w'), indent=1)
    import numpy as _np
    _k = locals().get('keep')
    _np.savez(a.out[:-5] + '.npz', pred=pred.cpu().numpy(), lab=p_lab.cpu().numpy(),
              keep=(_np.asarray(_k.cpu() if hasattr(_k, 'cpu') else _k) if _k is not None else _np.zeros(0)))
    print(res)


if __name__ == '__main__':
    main()
