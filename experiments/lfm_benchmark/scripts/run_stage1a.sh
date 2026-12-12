#!/usr/bin/env bash
set -euo pipefail
[[ "$(uname -s)" == Linux && "$(hostname -s)" == "${LFM_EXPECTED_HOST:-ai-px}" ]] || { echo BLOCKED_WRONG_HOST; exit 73; }
if grep -qiE 'microsoft|wsl' /proc/sys/kernel/osrelease; then echo BLOCKED_WRONG_HOST; exit 73; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GIT_OPTIONAL_LOCKS=0
here="$(cd -- "$(dirname -- "$0")" && pwd -P)"
root="$(git -C "$here" rev-parse --show-toplevel)"
cd -- "$root"
B="$root/experiments/lfm_benchmark"
PY="${LFM_PYTHON:-python}"
"$PY" -B "$B/server_guard.py"
RUN_ID="${1:-stage1a_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
[[ "$RUN_ID" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$ && "$RUN_ID" != *..* ]] || exit 64
for path in "$B" "$B/work/$RUN_ID/tmp" "$B/results/$RUN_ID"; do [[ "$(realpath -m "$path")" == "$path" ]] || exit 74; done
mkdir -p "$B/work/$RUN_ID/tmp" "$B/results/$RUN_ID"
export TMPDIR="$B/work/$RUN_ID/tmp" PYTHONPYCACHEPREFIX="$B/work/$RUN_ID/pycache" XDG_CACHE_HOME="$B/work/$RUN_ID/xdg"
export MPLCONFIGDIR="$B/work/$RUN_ID/mpl" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export LFM_PAIR_ACCESS_JOURNAL="$B/results/$RUN_ID/access.jsonl"
CLI="$B/benchmark.py"
source "$B/scripts/record.sh"
record scope_initial "$PY" "$B/scripts/scope_receipt.py" --run-id "$RUN_ID" --initial
record compile "$PY" -m compileall -q "$B/adapters" "$B/eval_pipelines" "$B/reporting" "$B/scripts" "$B/tests" "$B"/*.py
record shell_syntax bash -n "$B/scripts/run_stage1a.sh"
record cli_help "$PY" "$CLI" --help
if [[ ! -s "$B/results/$RUN_ID/environment.json" || ! -s "$B/results/$RUN_ID/smoke_manifest.json" ]]; then
    record audit "$PY" "$CLI" audit --run-id "$RUN_ID"
fi
record plan "$PY" "$CLI" plan --priority p0 --dry-run --run-id "$RUN_ID"
record pytest_all "$PY" -m pytest -q -o "cache_dir=$B/work/$RUN_ID/pytest_cache" --basetemp "$TMPDIR/pytest_$$" "$B/tests"
record dependencies env CUDA_VISIBLE_DEVICES= "$PY" "$B/scripts/verify_dependencies.py" --run-id "$RUN_ID"
record archive_sources env CUDA_VISIBLE_DEVICES= "$PY" "$B/scripts/archive_sources.py" --run-id "$RUN_ID"
record candidate_identity env CUDA_VISIBLE_DEVICES= "$PY" "$B/scripts/candidate_identity.py" --run-id "$RUN_ID"
gpulist="${LFM_SMOKE_GPUS:-auto}"
method="${LFM_SMOKE_MODEL:-s832}"
rc=0
record gpu_smoke "$PY" "$CLI" run --plan tp_dev_smoke9 --models "$method" --gpus "$gpulist" --shard-size 2 --verify-resume --resume --run-id "$RUN_ID" || rc=$?
record coordinates env CUDA_VISIBLE_DEVICES= "$PY" "$B/scripts/verify_assets.py" --run-id "$RUN_ID"
if [[ ! -s "$B/results/$RUN_ID/legacy_replay.json" ]]; then
    record legacy_replay env CUDA_VISIBLE_DEVICES= "$PY" "$B/scripts/replay_legacy.py" --run-id "$RUN_ID"
fi
for protocol in r0 u5 m10k_space; do
    eval_rc=0
    record "evaluate_$protocol" env CUDA_VISIBLE_DEVICES= "$PY" "$CLI" evaluate --plan tp_dev_smoke9 --models "$method" --protocol "$protocol" --cache-only --run-id "$RUN_ID" || eval_rc=$?
    if [[ "$eval_rc" -ne 0 && "$rc" -eq 0 ]]; then rc="$eval_rc"; fi
done
record scope_final "$PY" "$B/scripts/scope_receipt.py" --run-id "$RUN_ID"
record report env CUDA_VISIBLE_DEVICES= "$PY" "$CLI" report --run-id "$RUN_ID"
record report_rebuild env CUDA_VISIBLE_DEVICES= "$PY" "$B/scripts/verify_report.py" --run-id "$RUN_ID"
"$PY" "$B/scripts/test_receipt.py" --run-id "$RUN_ID"
exit "$rc"
