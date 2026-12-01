#!/bin/bash
set -euo pipefail
export LC_ALL=C LANG=C PRODUCTS_WEEK2_ROOT="$PWD"
umask 077
sha256sum --quiet -c source.sha256
host=$(cat host.txt)
test -s full/ogbn_products/processed/geometric_data_processed.pt
if [[ -f submission/ACCEPTED ]]; then cat submission/ACCEPTED; exit 0; fi
mkdir submission
printf 'host=%s\nqueue=normal\nslots=4\nexclusive=yes\nram_limit_mib=65536\nwalltime=0:30\ncreated=%s\n' \
  "$host" "$(date -u +%FT%TZ)" > submission/INTENT
sha256sum source.sha256 >> submission/INTENT
rc=0
bsub -J products-week2-activation-basis -q normal -m "$host" -x -n 4 -W 0:30 \
  -R 'span[hosts=1] rusage[mem=16384]' -M 65536 -gpu 'num=1:mode=shared:j_exclusive=yes' \
  -cwd "$PWD" -o "$PWD/week2.%J.out" -e "$PWD/week2.%J.err" \
  < scripts/run_products_week2.lsf > submission/bsub.out 2> submission/bsub.err || rc=$?
printf '%s\n' "$rc" > submission/exit-code
cat submission/bsub.out submission/bsub.err >&2
reply=$(cat submission/bsub.out)
pattern='^Job <([0-9]+)> is submitted to queue <normal>\.$'
if [[ $rc -ne 0 || ! $reply =~ $pattern ]]; then
  printf 'Unverified submission; reconcile the receipt before retrying\n' >&2
  exit 1
fi
printf '%s\n' "${BASH_REMATCH[1]}" | tee submission/ACCEPTED
