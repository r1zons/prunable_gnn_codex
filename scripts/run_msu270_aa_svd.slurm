#!/bin/bash
set -euo pipefail
export LC_ALL=C LANG=C PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
sha256sum --quiet -c source.sha256
phase=$1
inputs=$2
campaign=$3
shift 3
exec srun --ntasks=1 --gpu-bind=single:1 "$inputs/env/bin/python" -u scripts/run_msu270_aa_svd.py "$phase" "$inputs" "$campaign" "$@"
