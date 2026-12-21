#!/bin/bash
set -euo pipefail
export LC_ALL=C LANG=C PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
sha256sum --quiet -c source.sha256
phase=$1 dataset=$2 seed=$3 old=$4 products=$5 campaign=$6
shift 6
if [[ "$phase" == test ]]; then
    manifest=$(sha256sum research/experiments/msu270_test_amortization_20261221/SELECTION.json | cut -d' ' -f1)
    exec srun --ntasks=1 --gpu-bind=single:1 "$products/env/bin/python" -u scripts/run_msu270_followup_test.py "$dataset" "$old" "$products" "$campaign" "$manifest"
fi
exec srun --ntasks=1 --gpu-bind=single:1 "$products/env/bin/python" -u scripts/run_msu270_followup_cost.py "$phase" "$dataset" "$seed" "$old" "$products" "$campaign" "$@"
