#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENCV_OPENCL_RUNTIME=disabled PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 GIT_OPTIONAL_LOCKS=0
export PROSAC_SCRIPT_START_NS="$(date +%s%N)"
repo="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
probe="$repo/experiments/ccs_slim_v3_prosac_probe"
export TMPDIR="$probe/.runtime/tmp" XDG_CACHE_HOME="$probe/.runtime/xdg"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
python_bin="${PROSAC_PYTHON:-/home/gpudev02/miniconda3/envs/slim-bw/bin/python}"
args=()
while (($#)); do
    case "$1" in
        --python) python_bin="$2"; shift 2 ;;
        --python=*) python_bin="${1#*=}"; shift ;;
        *) args+=("$1"); shift ;;
    esac
done
cd "$repo"
exec nice -n 12 "$python_bin" "$probe/guard.py" "$probe/probe.py" "${args[@]}"
