#!/usr/bin/env bash
# Read-only: prints every number still marked pending in response_to_reviewers.tex. Writes nothing.
R=$HOME/PRISMA/runs; PY=$HOME/miniconda3/bin/python
echo "== fmid job"; tail -n 2 $R/jobs/fmid.log 2>/dev/null || echo "(no fmid.log)"
$PY - "$R" <<'PY'
import glob, json, os, sys
R = sys.argv[1]
def J(f):
    try: return json.load(open(f))
    except Exception: return None
def q(f):
    s = (J(f) or {}).get('summary', {})
    return {k: round(v['mean'], 4) for k, v in s.items() if isinstance(v, dict)} or None
print('\n== quality (Table q): metrics_train.json per protected set')
for f in sorted(glob.glob(f'{R}/prot_*/metrics_train.json')):
    print(f'{f.split("/")[-2]:<28}', q(f))
print('\n== victims: clean / held-out / prot-train / minors  (Table main, FaceNet, unprotected baselines)')
for d in sorted(glob.glob(f'{R}/victim_*/')):
    n = os.path.basename(d[:-1])
    if not any(k in n for k in ('fawkes', 'lowkey', 'clean', 'mid', 'facenet', 'dinov2')): continue
    r = J(d + 'results.json')
    if r: print(f'{n:<44} clean {r.get("clean_test_acc", 0):6.2f}  held-out {r.get("val_acc", 0):6.2f}  '
                f'prot-train {r.get("prot_train_acc") or 0:6.2f}  minors {r.get("clean_test_acc_subset") or 0:6.2f}')
    else: print(f'{n:<44} (no results.json yet)')
print('\n== realistic attacker (Table rev)')
for f in sorted(glob.glob(f'{R}/attacker/eval_*.json')):
    print(os.path.basename(f), json.dumps(J(f))[:300])
print('\n== other json results mentioning facenet or mid')
for f in sorted(glob.glob(f'{R}/**/*.json', recursive=True)):
    b = f.lower()
    if ('facenet' in b or 'mid' in b) and 'per_image' not in b and 'victim_' not in b:
        print(f.replace(R + '/', ''), json.dumps(J(f))[:300])
PY
echo; echo "== Fawkes CLI modes (is there a custom mode?)"
$HOME/miniconda3/envs/fawkes/bin/fawkes --help 2>/dev/null | grep -iE -- "-m|mode|--th|max-step|--lr" | head
echo; echo "== PRISMA stopping test in protect.py"
grep -nE "psnr|PSNR" $HOME/PRISMA/prisma_rerun/protect.py | head -12
echo; echo "== versions for env.txt"
$PY -c "import torch, torchvision, sys; print('python', sys.version.split()[0], '| torch', torch.__version__, '| torchvision', torchvision.__version__, '| cuda', torch.version.cuda)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
