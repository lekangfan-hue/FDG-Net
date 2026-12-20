#!/usr/bin/env bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
p=${PYTHON:-../FDG-Net/.venv/bin/python}
pids=()
for s in {126001..126005}; do
    "$p" -u -m experiments.fav.real "$s" >>results/fav/log/real_"$s".log 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
if ((rc)); then exit 1; fi
"$p" -m experiments.fav.real
