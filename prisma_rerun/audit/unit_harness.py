"""A1/A2/A3 one-batch unit test: runs the UNMODIFIED protect.py in-process on one batch and checks every step.

It wraps (does not change) a few library calls made from protect.py's own frames:
  torch.zeros_like (4-D, in main)     -> start of a batch: x0
  torch.autograd.grad (in main)       -> current adv A_k and raw gradient g_k
  torch.where (4-D, in main)          -> candidate x', previous adv, accept mask, new adv
  psnr_hvsm.torch.psnr_hvs_hvsm       -> PSNR-HVS-M of each candidate (stop rule)
  torch.nn.functional.conv2d (in objective) -> Gaussian smoothing calls, input shape, kernel
  torchvision.transforms.Compose      -> the augmentation pipeline protect.py builds
At every step it rebuilds the expected candidate for mu=1 and mu=0 from the recorded quantities:
  g_hat = g / ||g||_2 (per image);  m = g_hat + mu*m;  x' = clip(x0 + clip(A + alpha*m - x0, -eps, eps), 0, 1)
and checks the stop rule (accept iff PSNR-HVS-M(x') >= thr; rejected images stay frozen).
Writes <out>/unit.json. Only protect.py outputs go to <out>/prot (new directory)."""
import argparse, hashlib, json, os, re, runpy, sys, time

ap = argparse.ArgumentParser()
ap.add_argument('--code', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--thr', type=float, default=37.5)
ap.add_argument('--eps-guess', type=float, default=8 / 255)
ap.add_argument('protect_args', nargs=argparse.REMAINDER, help='after --: arguments for protect.py')
H = ap.parse_args()
pargs = H.protect_args[1:] if H.protect_args[:1] == ['--'] else H.protect_args
os.makedirs(H.out, exist_ok=True)
sys.path.insert(0, H.code); os.chdir(H.code)

import torch
import torch.nn.functional as F
import torchvision.transforms as T
import psnr_hvsm.torch as PHT

PROTECT = os.path.join(H.code, 'protect.py')
def from_protect(depth, names):
    f = sys._getframe(depth)
    return f.f_code.co_filename == PROTECT and f.f_code.co_name in names

S = dict(batches=[], conv=dict(calls=0, shapes=set(), kernel=None), compose=[], hv=None)
B = None   # current batch state

def new_batch(x0):
    global B
    if B is not None: S['batches'].append(close(B))
    n = x0.shape[0]
    B = dict(x0=x0.detach().clone(), m1=torch.zeros_like_orig(x0), m0=None, A=None, gh=None,
             active=torch.ones(n, dtype=torch.bool, device=x0.device), steps=torch.zeros(n, dtype=torch.long),
             err1=0.0, err0=0.0, err_where=0.0, stop_viol=0, k=0, alpha=None, eps_seen=0.0,
             rej_hv=[None] * n, rej_step=[None] * n, last_hv=[None] * n, rej_stepnorm=[None] * n,
             g0=None, n=n, x0hash=hashlib.md5(x0.detach().cpu().numpy().tobytes()).hexdigest())

def close(b):
    return dict(n=b['n'], steps_taken=b['k'], x0_md5=b['x0hash'], alpha_est=b['alpha'],
                max_err_mu1=b['err1'], max_err_mu0=b['err0'], max_err_where=b['err_where'],
                stop_rule_violations=b['stop_viol'], max_abs_change=b['eps_seen'],
                steps_per_image=b['steps'].tolist(),
                frozen_by_discard=[s is not None for s in b['rej_step']],
                rejected_candidate_hv=b['rej_hv'], last_accepted_hv=b['last_hv'],
                rejected_step_rms_8bit=b['rej_stepnorm'], grad0_md5=b['g0'])

torch.zeros_like_orig = torch.zeros_like
def zeros_like_w(t, *a, **k):
    r = torch.zeros_like_orig(t, *a, **k)
    if torch.is_tensor(t) and t.dim() == 4 and from_protect(2, ('main',)): new_batch(t)
    return r
torch.zeros_like = zeros_like_w

_grad = torch.autograd.grad
def grad_w(outputs, inputs, *a, **k):
    res = _grad(outputs, inputs, *a, **k)
    if B is not None and from_protect(2, ('main',)):
        A = (inputs if torch.is_tensor(inputs) else inputs[0]).detach()
        g = res[0].detach().float()
        gh = g / (g.flatten(1).norm(dim=1).view(-1, 1, 1, 1) + 1e-12)
        if B['k'] == 0:
            B['g0'] = hashlib.md5(gh[:2].half().cpu().numpy().tobytes()).hexdigest()
        B['A'] = A.clone(); B['gh'] = gh
        B['m1'] = gh + B['m1']; B['m0'] = gh
    return res
torch.autograd.grad = grad_w

_hv = PHT.psnr_hvs_hvsm
def hv_w(*a, **k):
    r = _hv(*a, **k)
    S['hv'] = r[1].detach().double().cpu()
    return r
PHT.psnr_hvs_hvsm = hv_w

_where = torch.where
def where_w(*a, **k):
    r = _where(*a, **k)
    if len(a) == 3 and torch.is_tensor(a[1]) and a[1].dim() == 4 and B is not None and from_protect(2, ('main',)):
        cond, new, old = a[0].view(-1), a[1].detach(), a[2].detach()
        x0, A = B['x0'], B['A']
        if B['alpha'] is None:   # step 0: m = g_hat, unclipped pixels give alpha
            d = (new - x0); gh = B['gh']
            msk = (gh.abs() > gh.abs().amax() * 1e-3) & (d.abs() < H.eps_guess * 0.99) & (new > 0) & (new < 1)
            B['alpha'] = float((d[msk] / gh[msk]).median()) if msk.any() else float('nan')
        al, ep = B['alpha'], H.eps_guess
        for mu, m in ((1, B['m1']), (0, B['m0'])):
            E = torch.clamp(x0 + torch.clamp(A + al * m - x0, -ep, ep), 0, 1)
            e = float((new - E).abs().amax())
            B['err1' if mu else 'err0'] = max(B['err1' if mu else 'err0'], e)
        B['err_where'] = max(B['err_where'], float((r - _where(a[0], new, old)).abs().amax()))
        B['eps_seen'] = max(B['eps_seen'], float((r - x0).abs().amax()))
        act = B['active'].nonzero().flatten().cpu().tolist()
        hv = S['hv']
        if hv is not None and len(hv) == len(act):
            for j, i in enumerate(act):
                good = bool(hv[j] >= H.thr)
                if good != bool(cond[i]): B['stop_viol'] += 1
                if good:
                    B['last_hv'][i] = float(hv[j]); B['steps'][i] += 1
                else:
                    B['rej_hv'][i] = float(hv[j]); B['rej_step'][i] = B['k']
                    B['rej_stepnorm'][i] = float(((new[i] - old[i]) * 255).pow(2).mean().sqrt())
        S['hv'] = None
        B['active'] = B['active'] & cond.bool()
        B['k'] += 1
    return r
torch.where = where_w

_conv = F.conv2d
def conv_w(inp, w, *a, **k):
    if from_protect(2, ('objective',)):
        S['conv']['calls'] += 1; S['conv']['shapes'].add(tuple(inp.shape[1:]))
        S['conv']['kernel'] = hashlib.md5(w.detach().cpu().numpy().tobytes()).hexdigest()
    return _conv(inp, w, *a, **k)
F.conv2d = conv_w

_compose_init = T.Compose.__init__
def compose_w(self, transforms):
    if from_protect(2, ('main',)): S['compose'].append([repr(t) for t in transforms])
    return _compose_init(self, transforms)
T.Compose.__init__ = compose_w

dst = os.path.join(H.out, 'prot')
argv = [PROTECT] + pargs + ['--dst', dst]
print('protect.py', ' '.join(argv[1:]), flush=True)
t0 = time.time()
sys.argv = argv
try:
    runpy.run_path(PROTECT, run_name='__main__')
    err = None
except SystemExit as e:
    err = None if not e.code else f'SystemExit {e.code}'
except Exception as e:
    import traceback; traceback.print_exc(); err = repr(e)
if B is not None: S['batches'].append(close(B))
summ = {}
for f in sorted(os.listdir(dst)) if os.path.isdir(dst) else []:
    if f.startswith('_protect_summary'):
        txt = open(os.path.join(dst, f)).read().split('\n')[0]
        for k, v in re.findall(r"'(\w+)': ([^,}]+)", txt): summ[k] = v.strip().strip("'")
tg = summ.get('targets') or (pargs[pargs.index('--targets') + 1] if '--targets' in pargs else '')
out = dict(protect_args=pargs, error=err, seconds=round(time.time() - t0, 1), protect_vars=summ,
           targets_md5=hashlib.md5(open(tg, 'rb').read()).hexdigest() if tg and os.path.isfile(tg) else None,
           smoothing=dict(calls=S['conv']['calls'], input_shapes=sorted(S['conv']['shapes']), kernel_md5=S['conv']['kernel']),
           augmentation_pipelines=S['compose'], batches=S['batches'])
json.dump(out, open(os.path.join(H.out, 'unit.json'), 'w'), indent=1)
for b in S['batches']:
    st = b['steps_per_image']
    print(f"batch n={b['n']} steps={b['steps_taken']} alpha_est={b['alpha_est']:.5g} err(mu=1)={b['max_err_mu1']:.2e} "
          f"err(mu=0)={b['max_err_mu0']:.2e} stop_violations={b['stop_rule_violations']} "
          f"steps/img min {min(st)} max {max(st)} frozen {sum(b['frozen_by_discard'])}/{b['n']}", flush=True)
print(f"smoothing calls {S['conv']['calls']} shapes {sorted(S['conv']['shapes'])}; pipelines {S['compose']}", flush=True)
print('UNIT DONE' if err is None else f'UNIT ERROR {err}', flush=True)
sys.exit(0 if err is None else 1)
