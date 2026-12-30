#!/bin/bash
# From the project root in a fresh copy. Sequential fallback needs one GPU.
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=.venv/bin/python
gpu=${1:-0}
test ! -e backbone/locked.json || { echo 'Use a fresh output directory to preserve recorded runs.'; exit 1; }
$PY backbone/net.py
for phase in pilot search; do
    seed=11
    if [[ $phase == search ]]; then seed=21; fi
    for name in A B_wide B_balanced B_deep C_wide C_balanced C_deep; do
        bash backbone/batch.sh "$phase" "$gpu/$name/$seed"
    done
    $PY backbone/check.py "$phase"
done
for seed in 22 23; do bash backbone/batch.sh search "$gpu/A/$seed"; done
$PY backbone/repeats.py
models=$($PY -c 'import json;print(*json.load(open("backbone/locked.json"))["models"])')
for phase in final test; do
    for name in $models; do
        for seed in 42 43 44; do bash backbone/batch.sh "$phase" "$gpu/$name/$seed"; done
    done
    if [[ $phase == final ]]; then $PY backbone/check.py final; fi
done
$PY backbone/metrics.py
$PY backbone/plot.py
$PY backbone/tables.py
