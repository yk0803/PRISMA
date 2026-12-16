"""A4: agreement between two per-probe prediction files (same probes)."""
import csv, json, sys
a, b, out = sys.argv[1:4]
A = {r['key']: r for r in csv.DictReader(open(a))}; B = {r['key']: r for r in csv.DictReader(open(b))}
ks = sorted(set(A) & set(B))
same_pred = sum(A[k]['pred'] == B[k]['pred'] for k in ks); same_ok = sum(A[k]['correct'] == B[k]['correct'] for k in ks)
r = dict(n=len(ks), acc_new=100 * sum(A[k]['correct'] == '1' for k in ks) / len(ks), acc_old=100 * sum(B[k]['correct'] == '1' for k in ks) / len(ks),
         same_predicted_class=same_pred, same_correctness=same_ok)
json.dump(r, open(out, 'w'), indent=1)
print(f"n={r['n']} acc new {r['acc_new']:.2f} old {r['acc_old']:.2f}  same predicted class {same_pred}/{len(ks)}  same correct/wrong {same_ok}/{len(ks)}")
