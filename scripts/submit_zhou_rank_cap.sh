#!/bin/bash
set -euo pipefail
export LC_ALL=C LANG=C RANK_CAP_ROOT="$PWD"
umask 077
export RANK_CAP_STAGE=${1:?stage}
wall=${2:?walltime}
attempt=${3:-initial}
dep=${4:-}
[[ $RANK_CAP_STAGE =~ ^(pilot|grid-(products|flickr)(-(101|202|303))?|final-(products|flickr))$ ]]
[[ $attempt =~ ^[a-zA-Z0-9_-]+$ ]]
[[ -z $dep || $dep =~ ^[0-9]+$ ]]
sha256sum --quiet -c source.sha256
mkdir -p submission
receipt="submission/$RANK_CAP_STAGE-$attempt"
if [[ -f "$receipt/ACCEPTED" ]]; then cat "$receipt/ACCEPTED"; exit 0; fi
mkdir "$receipt"
printf 'stage=%s\nhost=%s\nwalltime=%s\ndependency=%s\ncreated=%s\n' \
  "$RANK_CAP_STAGE" "$(cat host.txt)" "$wall" "$dep" "$(date -u +%FT%TZ)" > "$receipt/INTENT"
sha256sum source.sha256 >> "$receipt/INTENT"
dependency=()
if [[ -n $dep ]]; then dependency=(-w "done($dep)"); fi
rc=0
bsub -J "zhou-rank-cap-$RANK_CAP_STAGE" -q normal -m "$(cat host.txt)" -x -n 4 -W "$wall" \
  -R 'span[hosts=1] rusage[mem=16384]' -M 65536 -gpu 'num=1:mode=shared:j_exclusive=yes' \
  -cwd "$PWD" -o "$PWD/lsf.%J.out" -e "$PWD/lsf.%J.err" "${dependency[@]}" \
  < scripts/run_zhou_rank_cap.lsf > "$receipt/bsub.out" 2> "$receipt/bsub.err" || rc=$?
printf '%s\n' "$rc" > "$receipt/exit-code"
cat "$receipt/bsub.out" "$receipt/bsub.err" >&2
reply=$(cat "$receipt/bsub.out")
pattern='^Job <([0-9]+)> is submitted to queue <normal>\.$'
if [[ $rc -ne 0 || ! $reply =~ $pattern ]]; then
  printf 'Unverified submission for %s\n' "$RANK_CAP_STAGE" >&2
  exit 1
fi
printf '%s\n' "${BASH_REMATCH[1]}" | tee "$receipt/ACCEPTED"
