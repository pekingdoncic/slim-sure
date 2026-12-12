#!/usr/bin/env bash
set -euo pipefail
base="$(cd -- "$(dirname -- "$0")/.." && pwd -P)"
cd "$base/../.."
[[ "$(hostname -s)" == ai-px && "$(git rev-parse --show-toplevel)" == /home/gpudev02/project/slim-sure_work ]]
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENCV_OPENCL_RUNTIME=disabled GIT_OPTIONAL_LOCKS=0 PYTHONUNBUFFERED=1
exec /home/gpudev02/miniconda3/envs/slim-bw/bin/python "$base/tprun.py" "$@"
