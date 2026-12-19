#!/usr/bin/env bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
task=$1
n=${WORKERS:-10}
start=1501
if [[ $task == prepare || $task == confirm ]]; then start=1601; fi
pids=()
for ((i=0;i<n;i++)); do
    seeds=()
    for ((s=start+i;s<start+30;s+=n)); do if [[ "$s" != "${SKIP_SEED:-}" ]]; then seeds+=("$s"); fi; done
    CUDA_VISIBLE_DEVICES=$((i%2)) "${PYTHON:-../FDG-Net/.venv/bin/python}" -u -m experiments.matc.run "$task" "${seeds[@]}" > "results/matc/log/${task}_$i.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
tail -n 1 results/matc/log/"$task"_*.log
exit "$rc"
