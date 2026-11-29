#!/usr/bin/env bash
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
cd "$project"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$project/src:$project:${YAM_V4_TORCH_PATH:-$project/.venv/v4-cuda-python}"
exec flock /tmp/claude-gpu.lock "$project/.venv/bin/python" -B -P -u -m yam_bag_rl.policy_v51.run "$@"
