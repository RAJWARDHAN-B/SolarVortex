#!/usr/bin/env bash
# Run inside tmux from the server repository: bash ServerTerminalRun/methods.sh {check|teacher|topo|adaptive|all}
# Safe to rerun: finished work is skipped and interrupted training resumes from its last epoch.
set -Eeuo pipefail

stage="${1:-}"
case "$stage" in
    check) groups=(teacher topo adaptive) ;;
    teacher|topo|adaptive) groups=("$stage") ;;
    all) groups=(teacher topo adaptive) ;;
    *) echo "Usage: bash ServerTerminalRun/methods.sh {check|teacher|topo|adaptive|all}" >&2; exit 2 ;;
esac

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(git -C "$script_dir" rev-parse --show-toplevel)"
lock_dir="$script_dir/.solar-vortex-lite.lock"
if ! mkdir "$lock_dir"; then
    echo "ERROR: Another run may be active. Check it has stopped before removing: $lock_dir" >&2
    exit 1
fi
trap 'rmdir "$lock_dir"' EXIT

conda_executable="$(command -v conda || true)"
for candidate in "$HOME/anaconda3/bin/conda" "$HOME/miniconda3/bin/conda"; do
    if [ -z "$conda_executable" ] && [ -x "$candidate" ]; then conda_executable="$candidate"; fi
done
if [ -z "$conda_executable" ]; then echo "ERROR: conda was not found." >&2; exit 1; fi

py() {
    "$conda_executable" run --no-capture-output -n raj python -u "$@"
}

run_arm() {
    local arm="$1" fold="$2"
    shift 2
    echo "===== $arm | fold $fold | $(date -Iseconds) ====="
    py -m methods.run train --arm "$arm" --fold "$fold" "$@"
    py -m methods.run evaluate --arm "$arm" --fold "$fold" "$@"
}

run_group() {
    local group="$1" project="$2" fold arm
    local data="$project/dataset/dataset_20221008"
    local output="$project/results/methods-v2"
    local -a arms
    case "$group" in
        teacher) arms=(teacher student student-kd student-kd-thin) ;;
        topo) arms=(unet-fixed topo-gate topo-lattice) ;;
        adaptive) arms=(unet-fixed adaptive) ;;
    esac

    echo "Started $group ($stage): $(date -Iseconds)"
    git --no-pager -C "$repo_root" log -1 --format='Repository commit: %H %s'
    py -m methods.prepare "$data"
    py -m methods.splits --data-root "$data" --check
    # An explicit check must test the current code, not skip smoke runs left by an older version.
    if [ "$stage" = check ]; then rm -rf -- "$project/results/smoke-v2"; fi
    for arm in "${arms[@]}"; do
        py -m methods.run train --arm "$arm" --fold 0 --data-root "$data" \
            --output "$project/results/smoke-v2" --epochs 1 --repeats 1
    done
    if [ "$stage" != check ]; then
        for fold in 0 1 2 3 4; do
            for arm in "${arms[@]}"; do
                run_arm "$arm" "$fold" --data-root "$data" --output "$output"
            done
        done
        py -m methods.score "$group" --data-root "$data" --output "$output"
    fi
    echo "COMPLETE $group ($stage): $(date -Iseconds)"
}

main() {
    local group project log
    cd "$repo_root/Segmentation"
    py -c 'import shutil, torch; assert torch.cuda.is_available(), "CUDA unavailable"; assert torch.cuda.is_bf16_supported(), "bfloat16 unavailable"; assert shutil.disk_usage(".").free >= 30 * 2**30, "Keep at least 30 GiB free"'
    if [ "$stage" = check ]; then
        py -m unittest methods.test_methods
    fi
    for group in "${groups[@]}"; do
        case "$group" in
            teacher) project="$repo_root/Teacher-Student" ;;
            topo) project="$repo_root/TopoEL-Seg" ;;
            adaptive) project="$repo_root/Adaptive EL-Seg" ;;
        esac
        mkdir -p "$project/results"
        log="$(mktemp "$project/results/$stage.log.XXXXXXXX")"
        echo "Log: $log"
        run_group "$group" "$project" 2>&1 | tee "$log"
    done
}

main
