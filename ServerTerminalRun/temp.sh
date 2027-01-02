#!/usr/bin/env bash
# Run from the server checkout: bash ServerTerminalRun/temp.sh
set -Eeuo pipefail

if [ "$#" -ne 0 ]; then
    echo "Usage: bash ServerTerminalRun/temp.sh" >&2
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(git -C "$script_dir" rev-parse --show-toplevel)"
project="$repo/Adaptive EL-Seg"
output="$project/results/weight-floor-v1"
result="Adaptive EL-Seg/results/weight-floor-v1/adaptive_followup.json"
lock="$script_dir/.solar-vortex-lite.lock"

if ! mkdir "$lock"; then
    echo "ERROR: Another run may be active. Check it has stopped before removing: $lock" >&2
    exit 1
fi
trap 'rmdir "$lock"' EXIT
trap 'echo "ERROR: Adaptive follow-up stopped at line $LINENO; see the log above. Rerun after fixing the error." >&2' ERR

require_clean() {
    if [ -n "$(git -C "$repo" status --porcelain -- . ":(exclude,literal)$result")" ]; then
        echo "ERROR: Commit or set aside other checkout changes before running this job." >&2
        exit 1
    fi
}

require_clean
head="$(git -C "$repo" rev-parse HEAD)"
revision="$(git -C "$repo" --no-pager log -1 --format=%H -- Segmentation Segmentation_Lite/analysis/fold_scores.py ServerTerminalRun/temp.sh)"
git -C "$repo" var GIT_AUTHOR_IDENT >/dev/null
git -C "$repo" var GIT_COMMITTER_IDENT >/dev/null
conda_executable="$(command -v conda || true)"
for candidate in "$HOME/anaconda3/bin/conda" "$HOME/miniconda3/bin/conda"; do
    if [ -z "$conda_executable" ] && [ -x "$candidate" ]; then conda_executable="$candidate"; fi
done
if [ -z "$conda_executable" ]; then echo "ERROR: conda was not found." >&2; exit 1; fi

py() {
    "$conda_executable" run --no-capture-output -n raj python -u "$@"
}

main() {
    cd "$repo/Segmentation"
    local data="$project/dataset/dataset_20221008"
    local -a options=(--data-root "$data" --original "$project/results/methods-v2"
                      --output "$output" --revision "$revision")
    echo "Started Adaptive follow-up: $(date -Iseconds) | code revision: $revision"
    py -c 'import shutil, sys, torch; sys.exit(None if torch.cuda.is_available() and torch.cuda.is_bf16_supported() and shutil.disk_usage(sys.argv[1]).free >= 30 * 2**30 else "ERROR: Requires CUDA with bfloat16 and at least 30 GiB free in the results filesystem")' "$output"
    py -m methods.followup check "${options[@]}"
    py -m methods.run train --arm adaptive-weight-floor --fold 0 --data-root "$data" \
        --output "$project/results/smoke-weight-floor-v1/$revision" --epochs 1 --repeats 1
    py -m methods.followup train "${options[@]}"
    py -m methods.followup score "${options[@]}"
    require_clean
    if [ "$(git -C "$repo" rev-parse HEAD)" != "$head" ]; then
        echo "ERROR: HEAD changed during the job; inspect the checkout before committing." >&2
        exit 1
    fi
    git -C "$repo" add -f -- "$result"
    if git -C "$repo" diff --quiet HEAD -- "$result"; then
        echo "Result already committed; nothing new to commit."
    else
        git -C "$repo" commit --only -m "Record Adaptive EL-Seg weight-floor validation results" \
            -m "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>" -- "$result"
    fi
    echo "COMPLETE: $(date -Iseconds). Ready for git push."
}

mkdir -p "$output"
log="$(mktemp "$output/run.log.XXXXXXXX")"
echo "Log: $log"
main 2>&1 | tee "$log"
