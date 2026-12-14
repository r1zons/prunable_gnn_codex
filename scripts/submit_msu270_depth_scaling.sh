#!/bin/bash
set -euo pipefail
# On MSU-270, from the frozen runtime directory:
# submit_msu270_depth_scaling.sh VERIFIED_INPUT_DIRECTORY NEW_CAMPAIGN_DIR VERIFIED_A100_NODE
inputs=$(realpath "$1")
campaign=$(realpath "$2")
gpu_node=$3
[[ "$campaign" != "$inputs" && -d "$campaign" ]]
[[ "$gpu_node" =~ ^[A-Za-z0-9._-]+$ ]]
[[ -x "$inputs/env/bin/python" && -r "$inputs/stage-data.json" ]]
sha256sum --quiet -c source.sha256
exec 8>"$campaign/submission.lock"
flock -n 8
[[ ! -e "$campaign/submissions.tsv" ]]
: > "$campaign/submissions.tsv"
limits=(01:20:00 06:00:00 10:00:00)
dependency=()
for depth in 2 3 4; do
    checkpoint=()
    if [[ -d "$campaign/verified-input-L$depth" ]]; then
        checkpoint=(--checkpoint "$campaign/verified-input-L$depth")
    fi
    printf 'request\t%s\t%s\n' "$depth" "${limits[depth-2]}" | tee -a "$campaign/submissions.tsv"
    reply=$(sbatch --parsable --account="$(id -un)" --qos="$(id -un)" --partition=batch \
        --nodelist="$gpu_node" --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64G --gres=gpu:1 \
        --time="${limits[depth-2]}" --job-name="products-depth-L$depth" \
        --output="$campaign/slurm.%j.out" --error="$campaign/slurm.%j.err" \
        "${dependency[@]}" scripts/run_msu270_depth_scaling.slurm "$depth" "$inputs" "$campaign" "${checkpoint[@]}")
    job=${reply%%;*}
    [[ "$job" =~ ^[0-9]+$ ]]
    printf 'accepted\t%s\t%s\n' "$depth" "$job" | tee -a "$campaign/submissions.tsv"
    dependency=("--dependency=afterok:$job")
done
