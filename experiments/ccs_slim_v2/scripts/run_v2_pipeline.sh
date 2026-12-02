#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
root="${SLIM_REPO_ROOT:-}"
py="${SLIM_PYTHON:-${PYTHON:-python}}"
mode=smoke
only_info=0
argv=("$@")
while (($#)); do
    case "$1" in
        --python) py="${2:?}"; shift 2 ;;
        --python=*) py="${1#*=}"; shift ;;
        --repo-root) root="${2:?}"; shift 2 ;;
        --repo-root=*) root="${1#*=}"; shift ;;
        --mode) mode="${2:?}"; shift 2 ;;
        --mode=*) mode="${1#*=}"; shift ;;
        --help|-h|--dry-run) only_info=1; shift ;;
        *) shift ;;
    esac
done
root="${root:-$(git -C "$here" rev-parse --show-toplevel)}"
cd -- "$root"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
module=experiments.ccs_slim_v2.training.pipeline
if ((only_info)); then exec "$py" -u -m "$module" "${argv[@]}"; fi
export XDG_CACHE_HOME="$here/.cache"
export TMPDIR="$here/.cache/tmp" TORCH_HOME="$here/.cache/torch" MPLCONFIGDIR="$here/.cache/mpl"
export TRITON_CACHE_DIR="$here/.cache/triton" CUDA_CACHE_PATH="$here/.cache/cuda"
export TORCH_EXTENSIONS_DIR="$here/.cache/extensions" TORCHINDUCTOR_CACHE_DIR="$here/.cache/inductor"
export PYTHONPYCACHEPREFIX="$here/.cache/pyc" CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p "$TMPDIR"
id="$("$py" -m "$module" "${argv[@]}" --print-run-id)"
dir="$here/logs/$mode/$id"
mkdir -p -- "$dir"
stdbuf -oL -eL "$py" -u -m "$module" "${argv[@]}" --run-id "$id" 2>&1 | tee -a "$dir/terminal.log"
