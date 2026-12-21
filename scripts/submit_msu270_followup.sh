#!/bin/bash
set -euo pipefail
phase=$1 dataset=$2 seed=$3
old=$(realpath "$4") products=$(realpath "$5") campaign=$(realpath "$6")
node=$7 wall=$8 dependency=$9
shift 9
[[ "$campaign" != "$products" && "$campaign" != "$old" && "$dataset" =~ ^(arxiv|products)$ ]]
[[ "$node" =~ ^cn[0-9]{2}$ && "$wall" =~ ^[0-9]+:[0-5][0-9]:[0-5][0-9]$ ]]
[[ -x "$products/env/bin/python" && -r "$products/env.lock" ]]
key="$phase-$dataset-$seed"
if [[ "$phase" != pilot ]]; then
    pilot_id=$(cat "$campaign/submission/pilot-$dataset-17011/ACCEPTED")
    test -s "$campaign/pilot-inputs-$dataset-$pilot_id/completed.json"
    [[ -s "$campaign/EXECUTION.json" ]]
fi
if [[ $# -gt 0 ]]; then
    [[ "$phase" == blocks && "$1" == "--block" && "$2" =~ ^(cold|prepared)-[0-2]$ ]]
    key+="-$2"
fi
options=()
if [[ "$dependency" != "-" ]]; then
    [[ "$dependency" =~ ^[0-9]+$ ]]
    options+=(--dependency="afterany:$dependency")
fi
sha256sum --quiet -c source.sha256
mkdir -p "$campaign/submission"
exec 8>"$campaign/submission/lock"
flock -n 8
receipt="$campaign/submission/$key"
mkdir "$receipt"
user_name=$(id -un)
arguments=(--parsable --account="$user_name" --qos="$user_name" --partition=batch
           --nodelist="$node" --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gres=gpu:1
           --time="$wall" --job-name="pct-$key" "${options[@]}"
           --output="$campaign/slurm.%j.out" --error="$campaign/slurm.%j.err")
job=(scripts/run_msu270_followup.slurm "$phase" "$dataset" "$seed" "$old" "$products" "$campaign" "$@")
{
    date -u '+%FT%TZ'
    sha256sum source.sha256
    printf '%q ' sbatch "${arguments[@]}" "${job[@]}"
    printf '\n'
} >"$receipt/INTENT"
if ! sbatch "${arguments[@]}" "${job[@]}" >"$receipt/sbatch.out" 2>"$receipt/sbatch.err"; then
    cat "$receipt/sbatch.err" >&2
    exit 3
fi
answer=$(cat "$receipt/sbatch.out")
if [[ ! "$answer" =~ ^[0-9]+(\;[a-zA-Z0-9_-]+)?$ ]]; then
    printf 'Unresolved sbatch response preserved in %s\n' "$receipt" >&2
    exit 4
fi
id=${answer%%;*}
printf '%s\n' "$id" >"$receipt/ACCEPTED"
printf 'ACCEPTED %s %s\n' "$key" "$id"
