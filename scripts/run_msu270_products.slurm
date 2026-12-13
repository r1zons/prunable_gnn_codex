#!/bin/bash
set -euo pipefail
export LC_ALL=C LANG=C PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
sha256sum --quiet -c source.sha256
phase=$1
if [[ $phase == pilot ]]; then
    env/bin/python -m pytest -q tests/test_products_operator_order.py tests/test_neighbor_caps.py tests/test_zhou_rank_cap_offline.py
fi
exec srun --ntasks=1 --gpu-bind=single:1 env/bin/python -u scripts/run_msu270_products.py "$phase"
