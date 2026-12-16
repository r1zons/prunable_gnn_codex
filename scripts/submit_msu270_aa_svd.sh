#!/bin/bash
set -euo pipefail

phase=$1
inputs=$(realpath "$2")
campaign=$(realpath "$3")
node=$4
wall=$5
[[ "$campaign" != "$inputs" && -x "$inputs/env/bin/python" && -r "$inputs/env.lock" ]]
[[ "$node" =~ ^[a-zA-Z0-9._-]+$ && "$wall" =~ ^[0-9]+:[0-5][0-9]:[0-5][0-9]$ ]]
sha256sum --quiet -c source.sha256
mkdir -p "$campaign/submission"
exec 8>"$campaign/submission/lock"
flock -n 8
options=()
case "$phase" in
    pilot) ;;
    production)
        pilot=$(cat "$campaign/submission/pilot/ACCEPTED")
        [[ "$pilot" =~ ^[0-9]+$ ]]
        test -s "$campaign/pilot-$pilot/PILOT.json"
        test -s "$campaign/pilot-$pilot/completed.json"
        sacct -nX -P -j "$pilot" -o JobIDRaw,State,ExitCode |
            awk -F '|' -v id="$pilot" '$1==id && $2=="COMPLETED" && $3=="0:0" {ok=1} END{exit !ok}'
        options+=(--pilot-id "$pilot")
        ;;
    *) exit 2 ;;
esac
receipt="$campaign/submission/$phase"
mkdir "$receipt"
user_name=$(id -un)
arguments=(--parsable --account="$user_name" --qos="$user_name" --partition=batch
           --nodelist="$node" --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gres=gpu:1
           --time="$wall" --job-name="products-aa-svd-$phase"
           --output="$campaign/slurm.%j.out" --error="$campaign/slurm.%j.err")
{
    date -u '+%FT%TZ'
    sha256sum source.sha256
    printf '%q ' sbatch "${arguments[@]}" scripts/run_msu270_aa_svd.slurm "$phase" "$inputs" "$campaign" "${options[@]}"
    printf '\n'
} >"$receipt/INTENT"
if ! sbatch "${arguments[@]}" scripts/run_msu270_aa_svd.slurm "$phase" "$inputs" "$campaign" "${options[@]}" >"$receipt/sbatch.out" 2>"$receipt/sbatch.err"; then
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
printf 'ACCEPTED %s %s\n' "$phase" "$id"
