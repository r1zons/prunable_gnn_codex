#!/bin/bash
set -euo pipefail
export LC_ALL=C LANG=C PRODUCTS_ONEHOP_ROOT="$PWD"
umask 077
sha256sum --quiet -c source.sha256
host=$(cat host.txt)
test -s full/ogbn_products/processed/geometric_data_processed.pt
if [[ -f submission/ACCEPTED ]]; then cat submission/ACCEPTED; exit 0; fi
mkdir submission
printf 'host=%s\nqueue=normal\nslots=4\nexclusive=yes\nram_limit_mib=65536\nwalltime=1:30\ncreated=%s\n' \
  "$host" "$(date -u +%FT%TZ)" > submission/INTENT
sha256sum source.sha256 >> submission/INTENT
rc=0
bsub -J products-onehop-distillation -q normal -m "$host" -x -n 4 -W 1:30 \
  -R 'span[hosts=1] rusage[mem=16384]' -M 65536 -gpu 'num=1:mode=shared:j_exclusive=yes' \
  -cwd "$PWD" -o "$PWD/onehop.%J.out" -e "$PWD/onehop.%J.err" \
  < scripts/run_products_onehop.lsf > submission/bsub.out 2> submission/bsub.err || rc=$?
printf '%s\n' "$rc" > submission/exit-code
cat submission/bsub.out submission/bsub.err >&2
reply=$(cat submission/bsub.out)
pattern='^Job <([0-9]+)> is submitted to queue <normal>\.$'
if [[ $rc -ne 0 || ! $reply =~ $pattern ]]; then
  printf 'Unverified submission; reconcile the receipt before retrying\n' >&2
  exit 1
fi
printf '%s\n' "${BASH_REMATCH[1]}" | tee submission/ACCEPTED
