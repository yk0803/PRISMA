"""Collects every job's result lines (not progress lines) into REPORT_<stage>.txt."""
import glob, json, os, re, sys
A, stage = sys.argv[1], sys.argv[2]
order = sorted(glob.glob(os.path.join(A, 'state', '*.json')), key=os.path.getmtime)
out = [f'===== AUDIT REPORT stage {stage} =====']
prog = re.compile(r'^\s*batch \d+/\d+|^\s*\[[^\]]*\]\s*\d+/\d+|"epoch"|^>> |^shard ')
for f in order:
    s = json.load(open(f))
    if stage == 'A' and not re.match(r'(A|B3|B4)', s['job']): continue
    if stage == 'B' and not s['job'].startswith(('B1', 'B2', 'B_')): continue
    out.append(f"\n## {s['job']}  [{s['status']}]  log: {s['log']}")
    try: lines = open(s['log'], errors='ignore').read().splitlines()
    except Exception as e: lines = [repr(e)]
    keep = [l for l in lines if l.strip() and not prog.search(l) and 'Warning' not in l]
    out += keep[-60:]
txt = '\n'.join(out)
open(os.path.join(A, f'REPORT_{stage}.txt'), 'w').write(txt)
print(txt[-3000:]); print('REPORT ->', os.path.join(A, f'REPORT_{stage}.txt'))
