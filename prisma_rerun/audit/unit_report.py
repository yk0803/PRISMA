"""A1 report: compares the one-batch unit tests of all variants.
Checks per variant: update rule matches mu=1 (momentum) or mu=0 (no momentum); estimated alpha; stop rule;
smoothing calls; augmentation pipeline; same input images, targets, seed and settings as 'full' except the flag."""
import json, os, sys
U, out = sys.argv[1], sys.argv[2]
V = {}
for v in sorted(os.listdir(U)):
    f = os.path.join(U, v, 'unit.json')
    if os.path.isfile(f): V[v] = json.load(open(f))
EXPECT = dict(full=dict(mu=1, alpha=2 / 255, smooth=True, aug=True), nomom_a2=dict(mu=0, alpha=2 / 255, smooth=True, aug=True),
              nosmooth=dict(mu=1, alpha=2 / 255, smooth=False, aug=True), noaug=dict(mu=1, alpha=2 / 255, smooth=True, aug=False),
              nomom_a32=dict(mu=0, alpha=32 / 255, smooth=True, aug=True), full_a32=dict(mu=1, alpha=32 / 255, smooth=True, aug=True))
ref = V.get('full')
rep = {}
print(f'{"variant":10s} {"mu (fit)":9s} {"alpha est":>10s} {"exp":>8s} {"err mu=1":>9s} {"err mu=0":>9s} {"stop viol":>9s} {"smooth":>7s} '
      f'{"aug pipeline":38s} {"x0 same":>7s} {"g0 same":>7s} {"steps/img":>14s} {"frozen":>7s}')
for v, u in V.items():
    e = EXPECT.get(v, {})
    b = u['batches'][0] if u['batches'] else {}
    e1, e0 = b.get('max_err_mu1', float('nan')), b.get('max_err_mu0', float('nan'))
    mu = 1 if e1 < 1e-5 <= e0 else 0 if e0 < 1e-5 <= e1 else ('both' if e1 < 1e-5 and e0 < 1e-5 else 'none')
    pipe = u['augmentation_pipelines'][0] if u['augmentation_pipelines'] else []
    has_aug = any('Flip' in t or 'Jitter' in t or 'Rotation' in t for t in pipe)
    st = b.get('steps_per_image', [0])
    diff = {k: (ref['protect_vars'].get(k), u['protect_vars'].get(k)) for k in set(ref['protect_vars']) | set(u['protect_vars'])
            if ref and ref['protect_vars'].get(k) != u['protect_vars'].get(k) and k not in ('dst',)} if ref else {}
    ok = dict(update_rule=(mu == e.get('mu')), alpha=abs(b.get('alpha_est', 0) - e.get('alpha', 0)) < 0.05 * e.get('alpha', 1),
              stop_rule=b.get('stop_rule_violations', 1) == 0, smoothing=((u['smoothing']['calls'] > 0) == e.get('smooth')),
              augmentation=(has_aug == e.get('aug')), same_inputs=(ref is not None and b.get('x0_md5') == ref['batches'][0]['x0_md5']),
              same_targets=(ref is not None and u['targets_md5'] == ref['targets_md5']), cap=max(st) <= 1000, no_error=u['error'] is None)
    rep[v] = dict(checks=ok, all_pass=all(ok.values()), mu_fit=mu, alpha_est=b.get('alpha_est'), err_mu1=e1, err_mu0=e0,
                  smoothing=u['smoothing'], pipeline=pipe, settings_differing_from_full=diff, grad0_same_as_full=(ref is not None and b.get('grad0_md5') == ref['batches'][0]['grad0_md5']),
                  steps_per_image=st, frozen_by_discard=sum(b.get('frozen_by_discard', [])), n=b.get('n'),
                  rejected_candidate_hv=b.get('rejected_candidate_hv'), last_accepted_hv=b.get('last_accepted_hv'),
                  rejected_step_rms_8bit=b.get('rejected_step_rms_8bit'), seconds=u['seconds'])
    print(f"{v:10s} {str(mu):9s} {b.get('alpha_est', float('nan')):10.5f} {e.get('alpha', float('nan')):8.5f} {e1:9.1e} {e0:9.1e} "
          f"{b.get('stop_rule_violations', -1):9d} {u['smoothing']['calls']:7d} {str([t.split('(')[0] for t in pipe])[:38]:38s} "
          f"{str(rep[v]['checks']['same_inputs']):>7s} {str(rep[v]['grad0_same_as_full']):>7s} {min(st):5d}-{max(st):<5d}    "
          f"{rep[v]['frozen_by_discard']:3d}/{b.get('n', 0)}  {'PASS' if rep[v]['all_pass'] else 'FAIL ' + ','.join(k for k, x in ok.items() if not x)}")
    if diff: print(f"           settings that differ from full: {diff}")
json.dump(rep, open(out, 'w'), indent=1)
print('UNIT REPORT DONE ->', out)
