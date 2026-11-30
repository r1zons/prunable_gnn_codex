#!/bin/bash
set -euo pipefail
export LC_ALL=C LANG=C PRODUCTS_SERIES_ROOT="$PWD"
umask 077
stage=${1:?Specify dense, masks, finetune or test}
case "$stage" in
  dense) wall=0:40 ;;
  masks) wall=0:45; gate=verified-dense.sha256 ;;
  finetune) wall=2:30; gate=verified-masks.sha256 ;;
  test) wall=0:25; gate=verified-selection.sha256 ;;
  *) exit 2 ;;
esac
sha256sum --quiet -c source.sha256
if [[ -n ${gate:-} ]]; then sha256sum --quiet -c "$gate"; fi
host=$(cat host.txt)
test -s full/ogbn_products/processed/geometric_data_processed.pt
mkdir -p submission
receipt="submission/$stage"
if [[ -f "$receipt/ACCEPTED" ]]; then cat "$receipt/ACCEPTED"; exit 0; fi
mkdir "$receipt"
printf 'stage=%s\nhost=%s\nqueue=normal\nslots=4\nexclusive=yes\nram_limit_mib=65536\nwalltime=%s\ncreated=%s\n' \
  "$stage" "$host" "$wall" "$(date -u +%FT%TZ)" > "$receipt/INTENT"
sha256sum source.sha256 >> "$receipt/INTENT"
if [[ -n ${gate:-} ]]; then sha256sum "$gate" >> "$receipt/INTENT"; fi
export PRODUCTS_SERIES_STAGE="$stage"
rc=0
bsub -J "products-series1-$stage" -q normal -m "$host" -x -n 4 -W "$wall" \
  -R 'span[hosts=1] rusage[mem=16384]' -M 65536 -gpu 'num=1:mode=shared:j_exclusive=yes' \
  -cwd "$PWD" -o "$PWD/$stage.%J.out" -e "$PWD/$stage.%J.err" \
  < scripts/run_products_series1.lsf > "$receipt/bsub.out" 2> "$receipt/bsub.err" || rc=$?
printf '%s\n' "$rc" > "$receipt/exit-code"
cat "$receipt/bsub.out" "$receipt/bsub.err" >&2
reply=$(cat "$receipt/bsub.out")
pattern='^Job <([0-9]+)> is submitted to queue <normal>\.$'
if [[ $rc -ne 0 || ! $reply =~ $pattern ]]; then
  printf 'Unverified submission for %s\n' "$stage" >&2
  exit 1
fi
printf '%s\n' "${BASH_REMATCH[1]}" | tee "$receipt/ACCEPTED"
