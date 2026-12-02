#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
diag_root="$(cd "$script_dir/.." && pwd)"
root="${DIAG_REPO_ROOT:-$(git -C "$diag_root" rev-parse --show-toplevel)}"
py="${DIAG_PYTHON:-}"
if [[ -z "$py" ]]; then
    if [[ -n "${CONDA_PREFIX:-}" && -x "$CONDA_PREFIX/bin/python" ]]; then
        py="$CONDA_PREFIX/bin/python"
    elif [[ -x "$HOME/miniconda3/envs/slim-bw/bin/python" ]]; then
        py="$HOME/miniconda3/envs/slim-bw/bin/python"
    elif [[ -x "$root/.venv/bin/python" ]]; then
        py="$root/.venv/bin/python"
    else
        py="python3"
    fi
fi
gpu="${DIAG_GPU:-0}"
mode="${DIAG_MODE:-smoke}"
args=("$@")
for ((i=0;i<${#args[@]};i++)); do
    case "${args[i]}" in
        --repo-root) root="${args[i+1]}";;
        --repo-root=*) root="${args[i]#*=}";;
        --python) py="${args[i+1]}";;
        --python=*) py="${args[i]#*=}";;
        --gpu) gpu="${args[i+1]}";;
        --gpu=*) gpu="${args[i]#*=}";;
        --mode) mode="${args[i+1]}";;
        --mode=*) mode="${args[i]#*=}";;
    esac
done
export PYTHONPATH="$root" CUDA_VISIBLE_DEVICES="$gpu" CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for a in "${args[@]}"; do
    if [[ "$a" == --help || "$a" == -h ]]; then
        export CUDA_VISIBLE_DEVICES=""
        exec "$py" -m experiments.ccs_slim_v2_diag.diag.run --help
    fi
done
[[ "$mode" == smoke || "$mode" == full ]] || { echo 'mode must be smoke or full' >&2; exit 2; }
cache="$diag_root/.cache/$mode"
export TMPDIR="$cache/tmp" XDG_CACHE_HOME="$cache/xdg" TORCH_HOME="$cache/torch" HF_HOME="$cache/hf" MPLCONFIGDIR="$cache/mpl" CUDA_CACHE_PATH="$cache/cuda" TORCH_EXTENSIONS_DIR="$cache/extensions" TRITON_CACHE_DIR="$cache/triton" TORCHINDUCTOR_CACHE_DIR="$cache/inductor" NUMBA_CACHE_DIR="$cache/numba" PYTHONPYCACHEPREFIX="$cache/pycache"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$MPLCONFIGDIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$NUMBA_CACHE_DIR" "$diag_root/reports/$mode"
cd "$root"
log="$diag_root/reports/$mode/launcher_$(date -u +%Y%m%dT%H%M%S)_$$.log"
export DIAG_LAUNCH_LOG="$log"
stdbuf -oL -eL "$py" -u -m experiments.ccs_slim_v2_diag.diag.run "${args[@]}" 2>&1 | tee -a "$log"
