#!/bin/bash
set -euo pipefail
export LC_ALL=C LANG=C PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
sha256sum --quiet -c source.sha256
products=$3
exec srun --ntasks=1 --gpu-bind=single:1 "$products/env/bin/python" -u scripts/run_msu270_replication_boundary.py "$@"
