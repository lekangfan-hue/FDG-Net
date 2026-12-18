#!/usr/bin/env bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
pids=()
n=${WORKERS:-10}
for ((i=0;i<n;i++)); do
    ids=()
    for ((s=1501+i;s<=1530;s+=n)); do ids+=("$s"); done
    CUDA_VISIBLE_DEVICES=$((i%2)) "${PYTHON:-../FDG-Net/.venv/bin/python}" -u -m experiments.fsv.grid "${ids[@]}" > "results/fsv/log/grid_$i.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
tail -n 2 results/fsv/log/grid_*.log
exit "$rc"
