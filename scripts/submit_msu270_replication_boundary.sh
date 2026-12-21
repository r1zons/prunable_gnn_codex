#!/bin/bash
set -euo pipefail
dataset=$1
phase=$2
products=$(realpath "$3")
campaign=$(realpath "$4")
node=$5
wall=$6
previous=$7
shift 7
[[ "$campaign" != "$products" && "$dataset" =~ ^(arxiv|products)$ ]]
[[ "$node" =~ ^cn[0-9]{2}$ && "$wall" =~ ^[0-9]+:[0-5][0-9]:[0-5][0-9]$ ]]
[[ -x "$products/env/bin/python" && -r "$products/env.lock" ]]
case "$phase" in
    pilot) seed=16997; options=(--pilot) ;;
    17011|17021|17033)
        seed=$phase
        options=()
        pilot=$(cat "$campaign/submission/$dataset-pilot/ACCEPTED")
        [[ "$pilot" =~ ^[0-9]+$ ]]
        test -s "$campaign/$dataset-pilot-job-$pilot/completed.json"
        sacct -nX -P -j "$pilot" -o JobIDRaw,State,ExitCode |
            awk -F '|' -v id="$pilot" '$1==id && $2=="COMPLETED" && $3=="0:0" {ok=1} END{exit !ok}'
        test -s "$campaign/$dataset-RESOURCE_PLAN.json"
        ;;
    *) exit 2 ;;
esac
resource=()
if [[ "$previous" != "-" ]]; then
    [[ "$previous" =~ ^[0-9]+$ ]]
    resource+=(--dependency="afterany:$previous")
fi
sha256sum --quiet -c source.sha256
mkdir -p "$campaign/submission"
exec 8>"$campaign/submission/lock"
flock -n 8
receipt="$campaign/submission/$dataset-$phase"
mkdir "$receipt"
user_name=$(id -un)
arguments=(--parsable --account="$user_name" --qos="$user_name" --partition=batch
           --nodelist="$node" --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gres=gpu:1
           --time="$wall" --job-name="rank-cap-$dataset-$phase" "${resource[@]}"
           --output="$campaign/slurm.%j.out" --error="$campaign/slurm.%j.err")
job=(scripts/run_msu270_replication_boundary.slurm "$dataset" "$seed" "$products" "$campaign" "${options[@]}" "$@")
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
printf 'ACCEPTED %s %s %s\n' "$dataset" "$phase" "$id"
