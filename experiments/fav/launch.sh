#!/usr/bin/env bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
task=$1
n=${WORKERS:-10}
pids=()
for ((i=0;i<n;i++)); do
    seeds=()
    for ((s=1701+i;s<=1730;s+=n)); do seeds+=("$s"); done
    CUDA_VISIBLE_DEVICES=$((i%2)) "${PYTHON:-../FDG-Net/.venv/bin/python}" -u -m "experiments.fav.$task" "${seeds[@]}" >> "results/fav/log/${task}_$i.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
tail -n1 results/fav/log/"$task"_*.log
exit "$rc"
