#!/usr/bin/env bash
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$project"
run=runs/policy-v53-alt-train
torch_path="${YAM_V4_TORCH_PATH:-$project/.venv/v4-cuda-python}"
if [[ ${1:-} == prepare ]]; then
    shift
    exec "$project/scripts/run_py.sh" -m yam_bag_rl.policy_v53.inputs "$@"
fi
if [[ ${1:-} == tests ]]; then
    mkdir -p "$run"
    export MUJOCO_GL="${MUJOCO_GL:-egl}"
    exec flock /tmp/claude-gpu.lock bash -c '
        set -e
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 100 > "$1/unit_tests_memory_samples_mib.log" &
        monitor=$!
        trap "kill $monitor 2>/dev/null || true" EXIT
        scripts/run_py.sh -u -c "import sys; from pathlib import Path; sys.path[:0] = [str(Path(sys.argv[1]).resolve()), str(Path.cwd())]; import pytest; raise SystemExit(pytest.main([\"-q\", \"-rA\"]))" "$2" > "$1/unit_tests_final.log" 2>&1
    ' bash "$run" "$torch_path"
fi
if [[ ${1:-} == train || ${1:-} == train-only ]]; then
    "$project/scripts/run_policy_v53.sh" prepare
    roles=(full independent_kin fixed_absolute_matched_selector fixed_scaled_matched_selector)
    for role in "${roles[@]}"; do
        "$project/scripts/run_policy_v53.sh" refresh --role "$role" >> "$run/refresh.log" 2>&1
    done
    "$project/scripts/run_policy_v53.sh" preflight > "$run/evaluator_preflight.log" 2>&1
    for through in 7 14 22 30 36 42; do
        for role in "${roles[@]}"; do
            "$project/scripts/run_policy_v53.sh" joint --role "$role" --through-round "$through" >> "$run/joint.log" 2>&1
        done
    done
    if [[ $1 == train ]]; then
        "$project/scripts/run_policy_v53.sh" held-out > "$run/held_out.log" 2>&1
    fi
    exit
fi
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$project/src:$project:$torch_path"
exec flock /tmp/claude-gpu.lock "$project/.venv/bin/python" -B -P -u -m yam_bag_rl.policy_v53.run "$@"
