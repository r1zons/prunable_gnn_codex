#!/bin/bash
set -euo pipefail
export LC_ALL=C LANG=C PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
depth=$1
inputs=$2
campaign=$3
shift 3
sha256sum --quiet -c source.sha256
study=research/experiments/msu270_depth_scaling_20261214
exec srun --ntasks=1 --gpu-bind=single:1 "$inputs/env/bin/python" -u scripts/run_msu270_depth_scaling.py \
    --depth "$depth" --inputs "$inputs" --campaign "$campaign" \
    --config configs/experiments/msu270_depth_scaling.yaml --plan "$study/PLAN.json" "$@"
