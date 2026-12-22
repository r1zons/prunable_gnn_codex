#!/bin/bash
set -euo pipefail
phase=$1 study=$2 dataset=$3 seed=$4
archive=$(realpath "$5") inventory=$(realpath "$6") products=$(realpath "$7") campaign=$(realpath "$8")
node=$9 wall=${10} dependency=${11}
shift 11
[[ "$phase" =~ ^(pilot|campaign)$ && "$study" =~ ^[AB]$ && "$dataset" =~ ^(arxiv|products)$ ]]
[[ "$seed" =~ ^(17011|17021|17033|18011|18021|18033)$ ]]
[[ "$node" =~ ^(auto|cn[0-9]{2})$ && "$wall" =~ ^[0-9]+:[0-5][0-9]:[0-5][0-9]$ ]]
[[ -x "$products/env/bin/python" && "$campaign" != "$archive" && "$campaign" != "$inventory" ]]
options=()
[[ "$node" == auto ]] || options+=(--nodelist="$node")
if [[ "$dependency" != "-" ]]; then
    [[ "$dependency" =~ ^[0-9]+$ ]]
    options+=(--dependency="afterany:$dependency")
fi
if [[ "$phase" != pilot ]]; then
    pilot_id=$(cat "$campaign/submission/pilot-A-$dataset-17011/ACCEPTED")
    test -s "$campaign/pilot-$dataset-job-$pilot_id/completed.json"
    test -s "$campaign/EXECUTION.json"
fi
sha256sum --quiet -c source.sha256
mkdir -p "$campaign/submission"
exec 8>"$campaign/submission/lock"
flock -n 8
tag="$phase-$study-$dataset-$seed"
recovery=()
if [[ $# -gt 0 ]]; then
    [[ "$phase" == campaign && "$study" == B && "$1" == recovery && $# -le 2 ]]
    tag+="-recovery"
    if [[ $# == 2 ]]; then
        saved=$(realpath "$2")
        [[ "$saved" == "$campaign"/B-"$dataset"-"$seed"-job-* && -s "$saved/model.json" ]]
        recovery+=(--recover-from "$saved")
    fi
fi
receipt="$campaign/submission/$tag"
mkdir "$receipt"
user_name=$(id -un)
arguments=(--parsable --account="$user_name" --qos="$user_name" --partition=batch
           --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gres=gpu:1
           --time="$wall" --job-name="pct-$tag" "${options[@]}"
           --output="$campaign/slurm.%j.out" --error="$campaign/slurm.%j.err")
job=(scripts/run_msu270_order_transfer.slurm "$phase" "$study" "$dataset" "$seed" "$archive" "$inventory" "$products" "$campaign" "${recovery[@]}")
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
printf 'ACCEPTED %s %s\n' "$tag" "$id"
