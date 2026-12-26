#!/usr/bin/env bash
set -Eeuo pipefail

mode="${1:-}"
if [ "$#" -ne 1 ]; then
    echo "Usage: bash ServerTerminalRun/temp.txt {leakage|source|source-matched|msps-audit}" >&2
    exit 2
fi
case "$mode" in
    leakage|source|source-matched|msps-audit) ;;
    *) echo "ERROR: Unknown experiment: $mode" >&2; exit 2 ;;
esac

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(git -C "$script_dir" rev-parse --show-toplevel)"
lock_dir="$script_dir/.solar-vortex-lite.lock"
if ! mkdir "$lock_dir"; then
    echo "ERROR: A run may already be active. Verify it has stopped before clearing the lock: $lock_dir" >&2
    exit 1
fi
trap 'rmdir "$lock_dir"' EXIT
log="$(mktemp "$script_dir/solar-vortex-$mode.log.XXXXXXXX")"

if ! conda_executable="$(command -v conda)"; then
    if [ -x "$HOME/anaconda3/bin/conda" ]; then
        conda_executable="$HOME/anaconda3/bin/conda"
    elif [ -x "$HOME/miniconda3/bin/conda" ]; then
        conda_executable="$HOME/miniconda3/bin/conda"
    else
        echo "ERROR: conda was not found." >&2
        exit 1
    fi
fi

py() {
    "$conda_executable" run --no-capture-output -n raj python -u "$@"
}

run_one() {
    local model="$1" variant="$2" scheme="$3" suffix="$4"
    shift 4
    local name="$scheme-v1-pretrained-focus-b8-seed42-$suffix"
    local directory="results/runs/$model/$name"
    local state=""
    local reports=()
    echo "===== $model | $scheme | $suffix | $(date -Iseconds) ====="
    if [ -f "$directory/status.json" ]; then
        state="$(py -c 'import json, sys; print(json.load(open(sys.argv[1]))["state"])' "$directory/status.json")"
    fi
    if [ "$state" = completed ]; then
        echo "Training already completed: $directory"
    elif [ -f "$directory/checkpoints/last.pt" ]; then
        py -m training.run train --resume "$directory/checkpoints/last.pt" --device cuda
    elif [ -e "$directory" ]; then
        echo "ERROR: Existing run has no checkpoint; inspect it before rerunning: $directory" >&2
        return 1
    else
        py -m training.run train --model "$model" --variant "$variant" --init pretrained \
            --split "$scheme" "$@" --loss ce-dice-focus --epochs 50 --seed 42 \
            --learning-rate 0.0001 --batch-size 8 --device cuda --run-name "$name"
    fi

    shopt -s nullglob
    reports=("$directory"/evaluation/test-*/palette.json)
    shopt -u nullglob
    case "${#reports[@]}" in
        0) py -m training.run evaluate --run-dir "$directory" --eval-split test --device cuda --figures 6 ;;
        1) echo "Test report already saved: ${reports[0]}" ;;
        *) echo "ERROR: Multiple complete test reports in $directory; inspect before rerunning." >&2; return 1 ;;
    esac
}

run_experiment() {
    local fold arm prefix
    local summary="${mode//-/_}_v1_summary.json"
    echo "Started $mode: $(date -Iseconds)"
    echo "Log: $log"
    git -C "$repo_root" log -1 --format='Repository commit: %H %s'
    cd "$repo_root/Segmentation"
    if [ "$mode" = msps-audit ]; then
        py -m datasets.msps_audit --download --output ../Segmentation_Lite/analysis/msps_audit_v1.json
        echo "COMPLETE: $(date -Iseconds)"
        echo "Commit and push this log and Segmentation_Lite/analysis/msps_audit_v1.json. Do not commit the dataset."
        return
    fi
    py -c 'import shutil, torch; assert torch.cuda.is_available(), "CUDA unavailable"; assert shutil.disk_usage(".").free >= 20 * 2**30, "Keep at least 20 GiB free"'
    if [ "$mode" = source-matched ]; then
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 py ../Segmentation_Lite/analysis/shift_scores.py "$mode" --check-anchors
    else
        py ../Segmentation_Lite/analysis/shift_scores.py "$mode" --check
    fi

    if [ "$mode" = leakage ]; then
        for fold in 0 1 2 3 4; do
            for arm in leakage_clean leakage_related; do
                run_one solar-vortex-lite-mnv3l detail-context "$arm" "fold$fold" --fold "$fold"
                run_one deeplabv3plus-mnv3l dynamic "$arm" "fold$fold" --fold "$fold"
            done
        done
    elif [ "$mode" = source-matched ]; then
        for prefix in CSIR ARTS CFVS; do
            for fold in 0 1 2 3 4; do
                run_one solar-vortex-lite-mnv3l detail-context source_matched "$prefix-fold$fold" --holdout-source "$prefix" --fold "$fold"
                run_one unetpp dynamic source_matched "$prefix-fold$fold" --holdout-source "$prefix" --fold "$fold"
            done
        done
    else
        for prefix in CSIR ARTS CFVS; do
            run_one solar-vortex-lite-mnv3l detail-context source_holdout "$prefix" --holdout-source "$prefix"
            run_one deeplabv3plus-mnv3l dynamic source_holdout "$prefix" --holdout-source "$prefix"
            run_one deeplabv3plus dynamic source_holdout "$prefix" --holdout-source "$prefix"
            run_one unetpp dynamic source_holdout "$prefix" --holdout-source "$prefix"
        done
    fi

    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 py ../Segmentation_Lite/analysis/shift_scores.py "$mode"
    echo "COMPLETE: $(date -Iseconds)"
    echo "Commit and push this log, the new run directories, and Segmentation_Lite/analysis/$summary."
}

run_experiment 2>&1 | tee "$log"
