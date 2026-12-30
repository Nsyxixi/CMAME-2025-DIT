#!/bin/bash
set -eu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
mkdir -p backbone/logs
phase=$1
shift
pids=()
for job in "$@"; do
  IFS=/ read -r gpu name seed <<<"$job"
  logfile=backbone/logs/${phase}_${name}_${seed}.txt
  script=run
  if [[ $phase == test ]]; then script=test; fi
  CUDA_VISIBLE_DEVICES=$gpu .venv/bin/python -u backbone/$script.py "$phase" "$name" "$seed" > "$logfile" 2>&1 &
  pids+=($!)
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
