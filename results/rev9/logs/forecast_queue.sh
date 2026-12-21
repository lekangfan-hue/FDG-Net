#!/usr/bin/env bash
set -euo pipefail
cd /home/xyl001/zjy_work/FDG-Net-fav
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
p=../FDG-Net/.venv/bin/python
o=results/rev9
while [ ! -f "$o/logs/scale.log" ] || [ "$(grep -c 'scale complete' "$o/logs/scale.log" || true)" -lt 9 ]; do
    if grep -q '^RuntimeError:' "$o"/logs/{geometry,scale}.log 2>/dev/null; then exit 1; fi
    sleep 3
done
date
"$p" -u -m experiments.rev9.run forecast --all --resume
date
