#!/bin/bash
# Stream only completed or failed trial artifacts and their scheduler receipts.
set -euo pipefail
campaign=$(realpath "$1")
inventory=$(realpath "$2")
scope=$3
[[ "$scope" =~ ^(arxiv|products|all|A-arxiv|A-products)$ ]]
cd "$campaign"
selected=()
dirs=()
logs=()
shopt -s nullglob
for accepted in submission/campaign-*/ACCEPTED; do
    receipt=${accepted%/ACCEPTED}
    case "$receipt" in
      *-"$scope"-*) ;;
      *) [[ "$scope" == all ]] || continue ;;
    esac
    job=$(cat "$accepted")
    [[ "$job" =~ ^[0-9]+$ ]]
    selected+=("$job")
    dirs+=("$receipt")
    suffix=${receipt#submission/campaign-}
    suffix=${suffix%-recovery}
    for path in "$suffix-job-$job" "slurm.$job.out" "slurm.$job.err"; do
        [[ ! -e "$path" ]] || logs+=("$path")
    done
done
[[ ${#selected[@]} -gt 0 ]]
id_list=$(IFS=,; echo "${selected[*]}")
temp=$(mktemp -d)
trap 'rm -rf -- "$temp"' EXIT
sacct -nX -P -j "$id_list" -o JobIDRaw,JobName,State,ExitCode,Elapsed,Timelimit,NodeList,AllocTRES > "$temp/scheduler.psv"
count=$(awk -F'|' '$3 ~ /^(COMPLETED|FAILED|OUT_OF_MEMORY|TIMEOUT|CANCELLED|BOOT_FAIL|NODE_FAIL|DEADLINE|PREEMPTED)/ {n++} END{print 0+n}' "$temp/scheduler.psv")
if [[ "$count" != "${#selected[@]}" ]]; then
    cat "$temp/scheduler.psv" >&2
    exit 12
fi
files=(EXECUTION.json payload/SOURCE.json payload/source.sha256 "${dirs[@]}" "${logs[@]}")
if [[ -f recovery/payload/source.sha256 ]]; then
    files+=(recovery/payload/SOURCE.json recovery/payload/source.sha256)
fi
metadata=(scheduler.psv)
for dataset in arxiv products; do
    [[ "$scope" == all || "${scope##*-}" == "$dataset" ]] || continue
    cp "$inventory/inputs-$dataset/ready.json" "$temp/inputs-$dataset.ready.json"
    metadata+=("inputs-$dataset.ready.json")
done
find "${files[@]}" -type f -print0 | sort -z | xargs -0 sha256sum > "$temp/files.sha256"
(cd "$temp" && sha256sum "${metadata[@]}" >> files.sha256)
tar -czf - "${files[@]}" -C "$temp" "${metadata[@]}" files.sha256
