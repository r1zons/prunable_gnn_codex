#!/bin/bash
set -euo pipefail
export LC_ALL=C LANG=C BONSAI_K_NEIGHBOR_ROOT="$PWD"
umask 077
attempt=${1:-initial}
[[ $attempt =~ ^[a-zA-Z0-9_-]+$ ]]
sha256sum --quiet -c source.sha256
mkdir -p submission
receipt=submission/$attempt
if [[ -f $receipt/ACCEPTED ]]; then cat "$receipt/ACCEPTED"; exit 0; fi
mkdir "$receipt"
hosts='polus-c2-ib.bmc.hpc.cs.msu.ru polus-c3-ib.bmc.hpc.cs.msu.ru polus-c4-ib.bmc.hpc.cs.msu.ru'
if [[ -s run/environment.json ]]; then
  host=$(sed -n 's/.*"host": "\([^"]*\)".*/\1/p' run/environment.json)
  [[ " $hosts " == *" $host "* && -n $host ]]
  hosts=$host
fi
printf 'hosts=%s\nexclusive=yes\nqueue=normal\ncpus=4\nwall=2:30\ncreated=%s\n' "$hosts" "$(date -u +%FT%TZ)" > "$receipt/INTENT"
sha256sum source.sha256 >> "$receipt/INTENT"
rc=0
bsub -J bonsai-k-neighbor -q normal -m "$hosts" -x -n 4 -W 2:30 \
  -R 'span[hosts=1] rusage[mem=32768]' -M 65536 -gpu 'num=1:mode=shared:j_exclusive=yes' \
  -cwd "$PWD" -o "$PWD/lsf.%J.out" -e "$PWD/lsf.%J.err" \
  < scripts/run_bonsai_k_neighbor.lsf > "$receipt/bsub.out" 2> "$receipt/bsub.err" || rc=$?
printf '%s\n' "$rc" > "$receipt/exit-code"
cat "$receipt/bsub.out" "$receipt/bsub.err" >&2
reply=$(cat "$receipt/bsub.out")
pattern='^Job <([0-9]+)> is submitted to queue <normal>\.$'
if [[ $rc -ne 0 || ! $reply =~ $pattern ]]; then
  printf 'Unverified submission. Reconcile the receipt before retrying.\n' >&2
  exit 1
fi
printf '%s\n' "${BASH_REMATCH[1]}" | tee "$receipt/ACCEPTED"
