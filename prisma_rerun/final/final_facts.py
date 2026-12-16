"""Final round, part 1 (read only except new files in runs/final).
Modes: counts | config | facenet  ;  summary is written by final_summary.py
Usage: final_facts.py MODE --code C --data D --runs R --minors M --out O [--device cuda:0]"""
import argparse, csv, glob, hashlib, json, math, os, re, sys, time
ap = argparse.ArgumentParser()
ap.add_argument('mode'); ap.add_argument('--code'); ap.add_argument('--data'); ap.add_argument('--runs'); ap.add_argument('--minors')
ap.add_argument('--out', required=True); ap.add_argument('--device', default='cuda:0')
a = ap.parse_args(); OUT = a.out; os.makedirs(OUT, exist_ok=True)
def jdump(o, f): json.dump(o, open(f + '.tmp', 'w'), indent=1); os.replace(f + '.tmp', f)
IMG = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

if a.mode == 'counts':
    from PIL import Image
    minors = {l.strip() for l in open(a.minors) if l.strip()}
    res = dict(splits={}, minors_identities_in_list=len(minors)); stems = {}; t0 = last = time.time(); done = 0
    for sp in ('train', 'val', 'test'):
        root = f'{a.data}/{sp}'; ids = sorted(d for d in os.listdir(root) if os.path.isdir(f'{root}/{d}'))
        files, other, hidden, bad = [], [], [], []
        for c in ids:
            for f in sorted(os.listdir(f'{root}/{c}')):
                p = f'{root}/{c}/{f}'
                if f.startswith('.'): hidden.append(f'{c}/{f}'); continue
                if not f.lower().endswith(IMG): other.append(f'{c}/{f}'); continue
                files.append((c, f)); stems.setdefault(hashlib.md5(open(p, 'rb').read()).hexdigest(), []).append(f'{sp}/{c}/{f}')
                try:
                    with Image.open(p) as im: im.verify()
                except Exception as e: bad.append(f'{c}/{f}: {e!r}'[:120])
                done += 1
                if time.time() - last > 15: last = time.time(); print(f'  [counts] {done} images checked', flush=True)
        stray = [f for f in os.listdir(root) if os.path.isfile(f'{root}/{f}')]
        res['splits'][sp] = dict(identities=len(ids), images=len(files), minors_identities=len([c for c in ids if c in minors]),
                                 minors_images=sum(1 for c, _ in files if c in minors), unreadable=bad, non_image_files=other,
                                 hidden_files=hidden, files_at_split_root=stray)
    s = res['splits']; res['total_images'] = sum(v['images'] for v in s.values())
    res['total_minors_images'] = sum(v['minors_images'] for v in s.values())
    res['readable_total'] = res['total_images'] - sum(len(v['unreadable']) for v in s.values())
    dup = [v for v in stems.values() if len(v) > 1]
    res['identical_files'] = dict(groups=len(dup), across_splits=[v for v in dup if len({x.split('/')[0] for x in v}) > 1], within_split=[v for v in dup if len({x.split('/')[0] for x in v}) == 1])
    res['identities_union'] = len({c for sp in ('train', 'val', 'test') for c in os.listdir(f'{a.data}/{sp}') if os.path.isdir(f'{a.data}/{sp}/{c}')})
    res['answer_5662_or_5663'] = res['total_images']
    jdump(res, f'{OUT}/counts.json'); print(json.dumps({k: v for k, v in res.items() if k != 'splits'}, indent=1))
    for sp, v in s.items(): print(sp, {k: (len(x) if isinstance(x, list) else x) for k, x in v.items()})
    print('COUNTS DONE')

if a.mode == 'config':
    src = open(f'{a.code}/train_fr.py').read().splitlines()
    lines = {i + 1: l.strip() for i, l in enumerate(src) if re.search(r'StepLR|add_argument\(.--(bs|lr|epochs|patience|min-epochs|warmup|cosine|weight-decay|label-smoothing|img-size)', l)}
    run = {}
    for f in ('run_hvsm.sh', 'run_final.sh'):
        p = f'{a.code}/{f}'
        if os.path.isfile(p):
            run[f] = {i + 1: l.strip() for i, l in enumerate(open(p).read().splitlines()) if re.search(r'VIT=|--bs|dinov2|FN_FLAGS=', l)}
    saved = {}
    for d in sorted(glob.glob(f'{a.runs}/victim_*dinov2_vitb14')) + sorted(glob.glob(f'{a.runs}/victim_*_convnext_base'))[:1]:
        j = None
        for f in ('results.json', 'args.json', 'config.json'):
            if os.path.isfile(f'{d}/{f}'):
                try: j = json.load(open(f'{d}/{f}')); break
                except Exception: pass
        def find(o, keys, path=''):
            out = {}
            if isinstance(o, dict):
                for k, v in o.items():
                    if k in keys and not isinstance(v, (dict, list)): out[path + k] = v
                    out.update(find(v, keys, path + k + '.'))
            return out
        saved[os.path.basename(d)] = find(j, {'bs', 'batch_size', 'lr', 'epochs', 'cosine', 'warmup', 'arch'}) if j else 'no json'
    res = dict(train_fr_lines=lines, run_script_lines=run, saved_args=saved)
    jdump(res, f'{OUT}/config.json'); print(json.dumps(res, indent=1)); print('CONFIG DONE')

if a.mode == 'facenet':
    sys.path.insert(0, a.code)
    import torch
    from PIL import Image
    from torchvision import transforms as T
    import common
    R, D = a.runs, a.data
    classes = common.image_folder(f'{D}/train').classes; idx = {c: i for i, c in enumerate(classes)}
    items = [(p, c) for p, c in common.list_images(f'{D}/test')]
    found = sorted(glob.glob(f'{R}/victim_*facenet_ir*/model.pt'))
    print('facenet_ir victims found:', [os.path.dirname(f) for f in found], flush=True)
    want = {'unprotected': ['victim_clean_facenet_ir', 'victim_unprotected_facenet_ir'], 'prisma': ['victim_hvsm_facenet_ir'],
            'lowkey': ['victim_lowkey_facenet_ir'], 'fawkes_mid': ['victim_fawkes_mid_facenet_ir']}
    tfs = []
    if hasattr(common, 'eval_tf'): tfs.append(('common.eval_tf(160)', common.eval_tf(160)))
    tfs += [('resize160', T.Compose([T.Resize((160, 160)), T.ToTensor()])), ('common.EVAL_TF(224)', common.EVAL_TF)]
    preds, meta = {}, {}
    for name, cands in want.items():
        d = next((f'{R}/{c}' for c in cands if os.path.isfile(f'{R}/{c}/model.pt')), None)
        if d is None: meta[name] = 'model not found'; print(f'!! {name}: none of {cands}', flush=True); continue
        rj = json.load(open(f'{d}/results.json')); rj = rj[-1] if isinstance(rj, list) else rj; saved = rj.get('clean_test_acc')
        m = common.build_model('facenet_ir', len(classes), pretrained=False); rr = m.load_state_dict(torch.load(f'{d}/model.pt', map_location='cpu'), strict=False)
        assert not rr.missing_keys and all(k.startswith('enc.logits.') for k in rr.unexpected_keys), f'state_dict mismatch {rr}'
        print(f'  {name}: loaded {d}, ignored unused keys {rr.unexpected_keys}', flush=True); m.to(a.device).eval()
        for tn, tf in tfs:
            ok = []; last = time.time()
            with torch.no_grad():
                for i in range(0, len(items), 64):
                    ch = items[i:i + 64]; x = torch.stack([tf(Image.open(p).convert('RGB')) for p, _ in ch]).to(a.device)
                    ok += [int(k == idx[c]) for k, (_, c) in zip(m(x).argmax(1).tolist(), ch)]
                    if time.time() - last > 15: last = time.time(); print(f'  [{name} {tn}] {i + len(ch)}/{len(items)}', flush=True)
            acc = 100 * sum(ok) / len(ok); print(f'  {name}: {tn} acc {acc:.2f} saved {saved}', flush=True)
            if saved is None or abs(acc - saved) <= 0.2:
                preds[name] = ok; meta[name] = dict(dir=d, transform=tn, acc=acc, saved=saved, status='MATCH' if saved is not None else 'NO SAVED VALUE'); break
        else:
            meta[name] = dict(dir=d, status='MISMATCH', saved=saved); print(f'!! {name}: no transform reproduces {saved}', flush=True)
        with open(f'{OUT}/facenet_ft_{name}.csv', 'w') as fh:
            w = csv.writer(fh); w.writerow(['key', 'class', 'correct']); [w.writerow([f'{c}/{os.path.splitext(os.path.basename(p))[0]}', c, k]) for (p, c), k in zip(items, preds.get(name, []))]
    def mcn(A, B):
        b = sum(1 for x, y in zip(A, B) if x == 1 and y == 0); c = sum(1 for x, y in zip(A, B) if x == 0 and y == 1); n = b + c
        p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)
        return b, c, p
    tests = []
    for other in ('unprotected', 'lowkey', 'fawkes_mid'):
        if 'prisma' in preds and other in preds:
            b, c, p = mcn(preds['prisma'], preds[other])
            tests.append(dict(pair=f'PRISMA vs {other}', acc_prisma=100 * sum(preds['prisma']) / len(items), acc_other=100 * sum(preds[other]) / len(items),
                              prisma_correct_other_wrong=b, prisma_wrong_other_correct=c, p=p))
    o = sorted(range(len(tests)), key=lambda i: tests[i]['p']); run = 0
    for r, i in enumerate(o): run = max(run, min(1.0, (len(tests) - r) * tests[i]['p'])); tests[i]['p_holm'] = run
    jdump(dict(meta=meta, n=len(items), tests=tests), f'{OUT}/facenet_ft_mcnemar.json')
    for t in tests: print(f"{t['pair']}: {t['acc_prisma']:.2f} vs {t['acc_other']:.2f}  b01 {t['prisma_correct_other_wrong']} b10 {t['prisma_wrong_other_correct']}  p {t['p']:.3g}  Holm {t['p_holm']:.3g}")
    print('FACENET DONE')
