"""Status pane: every 15 s, one row per job: status, done/total, ETA, last result line."""
import glob, json, os, re, sys, time
from datetime import datetime
A, stage = sys.argv[1], sys.argv[2]
pat = re.compile(r'(\d+)/(\d+)'); ep = re.compile(r'"epoch": (\d+)')
def row(f):
    s = json.load(open(f)); log = s.get('log', '')
    try: lines = open(log, errors='ignore').read().splitlines()[-200:]
    except Exception: lines = []
    done = tot = None; last = ''
    for l in reversed(lines):
        m = ep.search(l)
        if m and done is None: done, tot = int(m.group(1)), 30
        m = pat.search(l)
        if m and done is None and int(m.group(2)) > 0: done, tot = int(m.group(1)), int(m.group(2))
        if not last and l.strip() and not pat.search(l) and not ep.search(l): last = l.strip()
    eta = ''
    if s['status'] == 'running' and done:
        el = (datetime.now() - datetime.strptime(s['start'], '%Y-%m-%d %H:%M:%S')).total_seconds()
        eta = f'{el * (tot - done) / done / 60:6.1f} min' if tot and done < tot else ''
    if s['status'] != 'running': done = None
    pr = (f'epoch {done}' if tot == 30 else f'{done}/{tot}') if done is not None else ''
    return f"{s['job'][:30]:30s} {s['status']:8s} {pr:>12s} {eta:>11s}  {last[:90]}"
while True:
    fs = sorted(glob.glob(os.path.join(A, 'state', '*.json')), key=os.path.getmtime)
    if stage == 'M': fs = [f for f in fs if os.path.basename(f).startswith('M_')]
    os.system('clear')
    print(f"audit stage {stage}   {datetime.now():%H:%M:%S}   jobs: {len(fs)}   (log folder {A}/logs)")
    print(f"{'job':30s} {'status':8s} {'done/total':>12s} {'ETA':>11s}  last result line")
    for f in fs[-40:]:
        try: print(row(f))
        except Exception as e: print(f'{os.path.basename(f)}: {e}')
    if os.path.exists(os.path.join(A, f'STAGE_{stage}_FINISHED')):
        print(f'\nSTAGE {stage} FINISHED -> {A}/REPORT_{stage}.txt'); time.sleep(120); break
    time.sleep(15)
