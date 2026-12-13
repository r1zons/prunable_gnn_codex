#!/bin/bash
set -euo pipefail
export LC_ALL=C LANG=C PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONPATH="$PWD/src"
export PIP_CACHE_DIR="$PWD/pip-cache"
sha256sum --quiet -c source.sha256
mkdir -p wheelhouse
if [[ ! -s env.lock ]]; then
    /usr/bin/python3 -m pip download --only-binary=:all: --dest wheelhouse virtualenv==20.28.1
    /usr/bin/python3 -m pip install --no-index --find-links wheelhouse --target bootstrap virtualenv==20.28.1
    PYTHONPATH="$PWD/bootstrap" /usr/bin/python3 -m virtualenv --no-download --app-data "$PWD/virtualenv-cache" env
    env/bin/python -m pip download --only-binary=:all: --dest wheelhouse \
      --extra-index-url https://download.pytorch.org/whl/cu118 \
      -r research/experiments/msu270_products_rank_cap_20261213/requirements.txt
    env/bin/python -m pip install --no-index --find-links wheelhouse \
      -r research/experiments/msu270_products_rank_cap_20261213/requirements.txt
    env/bin/python -m pip check
    env/bin/python -m pip freeze --all > env.lock
    sha256sum wheelhouse/* > wheels.sha256
fi
if [[ ! -s stage-data.json ]]; then
    env/bin/python -u scripts/stage_msu270_products.py
fi
