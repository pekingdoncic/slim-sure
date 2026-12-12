#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
audit_dir="$(cd "$(dirname "$0")/.." && pwd)"
repo="$(cd "$audit_dir/../.." && pwd)"
py="${REPRO_PYTHON:-}"
if [[ -z "$py" && -x "$HOME/miniconda3/envs/slim-bw/bin/python" ]]; then
    py="$HOME/miniconda3/envs/slim-bw/bin/python"
fi
py="${py:-python3}"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
for arg in "$@"; do
    if [[ "$arg" == --help || "$arg" == -h ]]; then
        exec "$py" -B -m experiments.ccs_slim_v2_repro_audit.audit.run --help
    fi
done
cache="$audit_dir/cache"
mkdir -p "$cache/tmp" "$audit_dir/reports"
export TMPDIR="$cache/tmp" XDG_CACHE_HOME="$cache/xdg" TORCH_HOME="$cache/torch"
export CUDA_CACHE_PATH="$cache/cuda" TRITON_CACHE_DIR="$cache/triton" TORCH_EXTENSIONS_DIR="$cache/extensions"
export MPLCONFIGDIR="$cache/mpl" NUMBA_CACHE_DIR="$cache/numba" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$repo"
stdbuf -oL -eL "$py" -B -m experiments.ccs_slim_v2_repro_audit.audit.run "$@" 2>&1 | tee -a "$audit_dir/reports/run.log"
