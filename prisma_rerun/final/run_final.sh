#!/usr/bin/env bash
# Final round, part 1 (facts). New outputs only, in ~/PRISMA/runs/final. Resumable. Lowkey part 2 was run as runs/lit_checks/H.
set -uo pipefail
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
FC=$(cd "$(dirname "$0")" && pwd); CODE=$(dirname "$FC"); export PYTHONPATH=$CODE
R=$HOME/PRISMA/runs; D=$HOME/PRISMA/PRISMA_data; M=$HOME/PRISMA/minors.txt; PY=$HOME/miniconda3/bin/python; PYF=$HOME/miniconda3/envs/fawkes/bin/python
GPU=${GPU:-0}; export CUDA_VISIBLE_DEVICES=$GPU
F=$R/final; ST=$F/state; LOG=$F/logs; mkdir -p "$ST" "$LOG"
ts () { date '+%Y-%m-%d %H:%M:%S'; }
job () { local n=$1 tot=$2; shift 2
  [ -f "$ST/$n.done" ] && { echo "[skip] $n"; return 0; }
  printf '{"job":"%s","status":"running","start":"%s","total":"%s","log":"%s"}\n' "$n" "$(ts)" "$tot" "$LOG/$n.log" > "$ST/$n.json"
  echo ">> $(ts) START $n"
  ( cd "$CODE" && stdbuf -oL -eL "$@" ) > "$LOG/$n.log" 2>&1; local rc=$?
  if [ $rc -eq 0 ]; then touch "$ST/$n.done"; sed -i 's/"running"/"done"/' "$ST/$n.json"; echo ">> $(ts) DONE  $n"
  else sed -i 's/"running"/"failed"/' "$ST/$n.json"; echo "!! $(ts) FAILED $n (exit $rc): $(tail -3 "$LOG/$n.log" | tr '\n' ' ')"; fi
  return $rc; }
envdump () {
  { echo "== $(date)"; uname -a; lscpu | grep 'Model name'; nvidia-smi --query-gpu=index,name,driver_version --format=csv; nvidia-smi | grep -o 'CUDA Version: [0-9.]*'
    echo "== prisma_rerun git"; git -C "$CODE" rev-parse HEAD 2>&1; git -C "$CODE" status --short 2>&1 | head -20
    for e in "PRISMA|$PY" "Fawkes|$PYF"; do echo; echo "======== ${e%%|*} env: ${e#*|}"; "${e#*|}" -V 2>&1; "${e#*|}" -m pip freeze 2>&1; done; } > "$F/env.txt"
  "$PY" - "$PY" "$PYF" "$F/env_keys.json" <<'PYEOF'
import json, subprocess, sys
keys = ['torch', 'torchvision', 'timm', 'numpy', 'scipy', 'pillow', 'opencv-python', 'opencv-python-headless', 'lpips', 'onnx', 'onnx2torch',
        'facenet-pytorch', 'scikit-image', 'tensorflow', 'tensorflow-gpu', 'keras', 'fawkes', 'mtcnn']
code = ("import sys, json, importlib.metadata as m\nr = {'python': sys.version.split()[0]}\n"
        "for k in %r:\n    try: r[k] = m.version(k)\n    except Exception: pass\n"
        "try:\n    import torch; r['cuda (torch)'] = torch.version.cuda; r['cudnn'] = torch.backends.cudnn.version()\nexcept Exception: pass\nprint(json.dumps(r))") % keys
out = {}
for name, py in (('PRISMA', sys.argv[1]), ('Fawkes', sys.argv[2])):
    try: out[name] = json.loads(subprocess.run([py, '-c', code], capture_output=True, text=True, timeout=300).stdout.strip().splitlines()[-1])
    except Exception as e: out[name] = {'error': repr(e)}
json.dump(out, open(sys.argv[3], 'w'), indent=1); print(json.dumps(out, indent=1))
PYEOF
  echo "ENV DONE -> $F/env.txt"; }
echo "== final round $(ts) on physical GPU $GPU"
FF=(--code "$CODE" --data "$D" --runs "$R" --minors "$M" --out "$F")
job F_counts "5663 images" "$PY" "$FC/final_facts.py" counts "${FF[@]}"
job F_config "1" "$PY" "$FC/final_facts.py" config "${FF[@]}"
export -f envdump; export PY PYF F CODE
job F_env "2 envs" bash -c envdump
job F_facenet "4 victims" "$PY" -W ignore "$FC/final_facts.py" facenet "${FF[@]}" --device cuda:0
rm -f "$ST/F_summary.done"; job F_summary "1" "$PY" "$FC/final_summary.py" "$R"
echo "== final round finished $(ts)"; touch "$F/STAGE_F_FINISHED"
