#!/usr/bin/env bash
# 在已配置的评测服务器上使用本轮冻结的三个模型、三套图对和原始运行目录。
set -euo pipefail

usage() {
    cat <<'HELP'
用法  bash scripts/run_comparison3.sh [操作] [模型] [数据集]

  status   查看真实分片、计分和定位进度（默认）
  plan     列出各阶段的实际命令和完成情况，仅读取记录
  run      在前台启动或续跑，复用已完成阶段，已有调度器时显示进度
  verify   在 CPU 上校验指定结果，检查分片散列、几何分数和查询位姿
  report   九组齐备后重新核验并生成全量对比表

模型选 all、sure、slim 或 fixed8，数据集选 all、tp、eth 或 inloc。
省略筛选项时默认为 all。report 只支持全量。运行目录为 comparison3_20261211_v1。
示例
  bash scripts/run_comparison3.sh status
  bash scripts/run_comparison3.sh plan sure tp
  bash scripts/run_comparison3.sh run
  bash scripts/run_comparison3.sh verify fixed8 eth
  bash scripts/run_comparison3.sh report
HELP
}

action=${1:-status}
model=${2:-all}
domain=${3:-all}
case "$action" in
    -h|--help|help) usage; exit 0 ;;
    status|plan|run|verify|report) ;;
    *) usage >&2; exit 64 ;;
esac
if (( $# > 3 )); then usage >&2; exit 64; fi
case "${model,,}" in
    sure) model=SURE ;;
    slim) model=SLiM ;;
    fixed8|all) model=${model,,} ;;
    *) usage >&2; exit 64 ;;
esac
case "${domain,,}" in
    all|tp|eth|inloc) domain=${domain,,} ;;
    *) usage >&2; exit 64 ;;
esac
if [[ $action == report && ( $model != all || $domain != all ) ]]; then
    usage >&2
    exit 64
fi

cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
[[ $PWD == /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark ]] || exit 73
[[ $(id -un) == gpudev02 && $(hostname -s) == ai-px ]] || exit 73
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 GIT_OPTIONAL_LOCKS=0
export CUDA_VISIBLE_DEVICES='' CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE
python_bin="$HOME/miniconda3/envs/slim-bw/bin/python"
job="$PWD/scripts/comparison3"
output="$PWD/results/comparison3_20261211_v1"
"$python_bin" -B server_guard.py >/dev/null
[[ -f "$job/monitor.py" && -d "$output" ]] || {
    echo "请检查脚本依赖 $job 和本轮登记的结果目录 $output" >&2
    exit 66
}

# The Python controller owns the stage locks, GPU queue, and per-model environments.
if [[ $action == run ]]; then
    rc=0
    "$python_bin" -B "$job/monitor.py" --model "$model" --domain "$domain" || rc=$?
    if (( rc == 75 )); then
        echo '当前调度器已在运行，下面显示所选任务的进度。'
        action=status
    elif (( rc != 0 )); then
        exit "$rc"
    elif [[ $model == all && $domain == all ]]; then
        action=report
    else
        action=verify
    fi
fi

"$python_bin" -B - "$job" "$action" "$model" "$domain" <<'PY'
import shlex
import sys

job, action, model, domain = sys.argv[1:]
sys.path.insert(0, job)
from common import BASE, read_json
from monitor import PARENT, RUNS, TARGET, busy, finished, schedule, state, stages_for, progress_line

tasks = []
for name, rid in RUNS.items():
    if model not in ("all", name):
        continue
    for ds in TARGET:
        if domain not in ("all", ds):
            continue
        result = state(BASE / "results" / rid, ds)
        phases = stages_for(ds)
        ready = all(finished(result, ds, phase) for phase in phases)
        tasks.append((name, ds, ready))
        print(progress_line(name, ds, result))
        if action == "plan":
            for phase in phases:
                cmd = schedule(name, ds, phase, result)
                flag = "已完成" if finished(result, ds, phase) else "未完成"
                print(f"  [{flag}] {shlex.join(cmd) if cmd else phase + ' 等待上游输入'}")

print(f"已完成 {sum(done for _, _, done in tasks)}/{len(tasks)} 组")
if action in ("status", "plan"):
    if busy(PARENT / "controller.lock"):
        print("调度器正在运行")
    print(f"评测目录 {PARENT}")
    if (PARENT / "FINAL_COMPARISON.md").is_file():
        print(PARENT / "FINAL_COMPARISON.md")
    raise SystemExit(0)

from final_check import audit, publish
if action == "verify":
    for name, ds, ready in tasks:
        if ready:
            checked = audit(name, ds)
            print(f"核验通过 {name} {ds}，共 {checked['cache']['shards']} 个匹配分片")
if not all(ready for _, _, ready in tasks):
    print("部分结果仍在等待计分。", file=sys.stderr)
    raise SystemExit(3)
if action == "report":
    import final_details
    from common import locked
    with locked(PARENT / "publish.lock"):
        support = PARENT / "tp_keypoint_distribution.json"
        if not support.exists() or read_json(support)["bags"] != 840:
            import tp_keypoint_distribution
            tp_keypoint_distribution.main()
        publish()
        final_details.main()
    print(PARENT / "FINAL_COMPARISON.md")
PY
