#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
root="${SLIM_REPO_ROOT:-$(git -C "$here" rev-parse --show-toplevel)}"
py="${SLIM_PYTHON:-${PYTHON:-}}"
gpu="${CUDA_VISIBLE_DEVICES:-0}"
args=("$@")
while (($#)); do
    case "$1" in
        --repo-root) root="$2"; shift 2 ;;
        --repo-root=*) root="${1#*=}"; shift ;;
        --python) py="$2"; shift 2 ;;
        --python=*) py="${1#*=}"; shift ;;
        --gpu) gpu="$2"; shift 2 ;;
        --gpu=*) gpu="${1#*=}"; shift ;;
        *) shift ;;
    esac
done
if [[ -z "$py" ]]; then
    py=python
    if [[ -x "$HOME/miniconda3/envs/slim-bw/bin/python" ]]; then py="$HOME/miniconda3/envs/slim-bw/bin/python"; fi
fi
cd -- "$root"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$gpu" CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$here/.cache" TMPDIR="$here/.cache/tmp" TORCH_HOME="$here/.cache/torch"
export MPLCONFIGDIR="$here/.cache/mpl" TRITON_CACHE_DIR="$here/.cache/triton" CUDA_CACHE_PATH="$here/.cache/cuda"
export TORCH_EXTENSIONS_DIR="$here/.cache/extensions" TORCHINDUCTOR_CACHE_DIR="$here/.cache/inductor"
export NUMBA_CACHE_DIR="$here/.cache/numba" PYTHONPYCACHEPREFIX="$here/.cache/pyc"
mkdir -p "$TMPDIR"
if "$py" -c 'from importlib.metadata import version; from packaging.version import Version; import sys; sys.exit(Version(version("torch")) < Version("2.2"))'; then
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
fi
exec "$py" -u -m experiments.ccs_slim_v3.training.train_v3 "${args[@]}"
