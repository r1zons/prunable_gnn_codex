#!/bin/bash
# Use only from the immutable campaign root on the LSF submission host.
set -euo pipefail
export LC_ALL=C LANG=C PRODUCTS_PROFILE_ROOT="$PWD"
umask 077
sha256sum --quiet -c source.sha256
host=$(cat host.txt)
cache=full/ogbn_products/processed/geometric_data_processed.pt
test -s "$cache"
test -d deps/ogb
mkdir -p submission

submit_one() (
  order=$1
  predecessor=${2:-}
  receipt="submission/$order"
  dependency=none
  set --
  if [[ -n $predecessor ]]; then
    [[ $predecessor =~ ^[0-9]+$ ]]
    dependency="done($predecessor)"
    set -- -w "$dependency"
  fi
  if [[ -d $receipt ]]; then
    if [[ -f $receipt/ACCEPTED && $(cat "$receipt/dependency") == "$dependency" ]]; then
      read -r accepted < "$receipt/ACCEPTED"
      [[ $accepted =~ ^[0-9]+$ ]]
      printf '%s\n' "$accepted"
      exit 0
    fi
    printf 'Prior submission intent for configuration %s requires reconciliation\n' "$order" >&2
    exit 1
  fi
  mkdir "$receipt"
  printf '%s\n' "$dependency" > "$receipt/dependency"
  printf 'order=%s\nhost=%s\nqueue=normal\nslots=4\nexclusive=yes\ngpu=num=1:mode=shared:j_exclusive=yes\nram_reserved_mib=16384\nram_limit_mib=65536\nwalltime=0:30\ndependency=%s\ncreated=%s\n' \
    "$order" "$host" "$dependency" "$(date -u +%FT%TZ)" > "$receipt/INTENT"
  sha256sum source.sha256 >> "$receipt/INTENT"
  export PRODUCTS_PROFILE_ORDER="$order"
  rc=0
  bsub -J "products-profile-20261130-$order" -q normal -m "$host" -x -n 4 -W 0:30 \
    -R 'span[hosts=1] rusage[mem=16384]' -M 65536 -gpu 'num=1:mode=shared:j_exclusive=yes' \
    -cwd "$PWD" -o "$PWD/profile.$order.%J.out" -e "$PWD/profile.$order.%J.err" "$@" \
    < scripts/run_products_profile.lsf > "$receipt/bsub.out" 2> "$receipt/bsub.err" || rc=$?
  printf '%s\n' "$rc" > "$receipt/exit-code"
  cat "$receipt/bsub.out" "$receipt/bsub.err" >&2
  reply=$(cat "$receipt/bsub.out")
  pattern='^Job <([0-9]+)> is submitted to queue <normal>\.$'
  if [[ $rc -ne 0 || ! $reply =~ $pattern ]]; then
    printf 'Unverified submission for configuration %s\n' "$order" >&2
    exit 1
  fi
  accepted=${BASH_REMATCH[1]}
  printf '%s\n' "$accepted" > "$receipt/ACCEPTED"
  printf '%s\n' "$accepted"
)

case "${1:?Use baseline or chain}" in
  baseline)
    accepted=$(submit_one 1)
    printf '1\t%s\tnone\n' "$accepted"
    ;;
  chain)
    read -r previous < submission/1/ACCEPTED
    grep -q "  profile\.1\.$previous\.json\$" baseline.verified.sha256
    sha256sum --quiet -c baseline.verified.sha256
    for order in 2 3 4 5 6 7; do
      accepted=$(submit_one "$order" "$previous")
      printf '%s\t%s\tdone(%s)\n' "$order" "$accepted" "$previous"
      previous=$accepted
    done
    ;;
  *) exit 2 ;;
esac
