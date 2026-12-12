# 实测验收归档

## 运行 stage1a_20261208T093023Z_1681117

运行 `stage1a_20261208T093023Z_1681117`，主机 `ai-px`，解释器 `/home/gpudev02/miniconda3/envs/slim-bw/bin/python`。

|命令标签|开始 UTC|结束 UTC|退出码|测试回执|
|---|---|---|---:|---|
|cli_help|2026-12-08T09:33:37Z|2026-12-08T09:33:37Z|0|—|
|pytest_cache_io|2026-12-08T09:35:46Z|2026-12-08T09:35:47Z|0|3 passed|
|audit|2026-12-08T09:33:37Z|2026-12-08T09:35:51Z|0|—|
|plan|2026-12-08T09:35:51Z|2026-12-08T09:35:51Z|0|—|
|pytest_scope|2026-12-08T09:35:51Z|2026-12-08T09:35:52Z|0|5 passed|
|pytest_adapter|2026-12-08T09:38:15Z|2026-12-08T09:38:19Z|0|4 passed|
|pytest_geometry|2026-12-08T09:41:21Z|2026-12-08T09:41:22Z|0|6 passed|
|legacy_replay|2026-12-08T09:41:42Z|2026-12-08T09:42:10Z|0|—|
|pytest_bridges|2026-12-08T09:42:53Z|2026-12-08T09:42:54Z|0|2 passed|
|coordinates|2026-12-08T09:44:44Z|2026-12-08T09:44:47Z|0|—|
|dependencies|2026-12-08T09:44:47Z|2026-12-08T09:44:53Z|0|—|
|archive_sources|2026-12-08T09:49:27Z|2026-12-08T09:49:28Z|0|—|
|compile|2026-12-08T09:52:03Z|2026-12-08T09:52:03Z|0|—|
|shell_syntax|2026-12-08T09:52:03Z|2026-12-08T09:52:03Z|0|—|
|help_audit|2026-12-08T09:52:03Z|2026-12-08T09:52:03Z|0|—|
|help_plan|2026-12-08T09:52:03Z|2026-12-08T09:52:03Z|0|—|
|help_run|2026-12-08T09:52:03Z|2026-12-08T09:52:03Z|0|—|
|help_evaluate|2026-12-08T09:52:03Z|2026-12-08T09:52:03Z|0|—|
|help_report|2026-12-08T09:52:03Z|2026-12-08T09:52:04Z|0|—|
|pytest_all|2026-12-08T09:52:04Z|2026-12-08T09:52:10Z|0|27 passed|
|gpu_smoke|2026-12-08T09:52:10Z|2026-12-08T09:52:11Z|75|—|
|evaluate_r0|2026-12-08T09:52:11Z|2026-12-08T09:52:11Z|75|—|
|evaluate_u5|2026-12-08T09:52:11Z|2026-12-08T09:52:12Z|75|—|
|evaluate_m10k_space|2026-12-08T09:52:12Z|2026-12-08T09:52:12Z|75|—|
|scope_final|2026-12-08T09:52:12Z|2026-12-08T09:52:13Z|0|—|
|report|2026-12-08T09:52:13Z|2026-12-08T09:52:13Z|0|—|
|candidate_identity|2026-12-08T09:52:59Z|2026-12-08T09:52:59Z|0|—|
|report_rebuild|2026-12-08T09:52:59Z|2026-12-08T09:52:59Z|0|—|
|compile_final|2026-12-08T09:54:48Z|2026-12-08T09:54:48Z|0|—|
|shell_final|2026-12-08T09:54:48Z|2026-12-08T09:54:48Z|0|—|
|pytest_final|2026-12-08T09:54:48Z|2026-12-08T09:54:55Z|0|27 passed|
|dependencies_final|2026-12-08T09:54:55Z|2026-12-08T09:55:01Z|0|—|
|candidate_final|2026-12-08T09:55:01Z|2026-12-08T09:55:01Z|0|—|
|scope_final_verified|2026-12-08T09:55:01Z|2026-12-08T09:55:01Z|0|—|
|rebuild_final|2026-12-08T09:55:01Z|2026-12-08T09:55:02Z|0|—|

## 精确命令

- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/benchmark.py --help `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python -m pytest -q -o cache_dir=/home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/work/stage1a_20261208T093023Z_1681117/pytest_cache_io --basetemp /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/work/stage1a_20261208T093023Z_1681117/tmp/cache_tests /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/tests/test_cache.py `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/benchmark.py audit --run-id stage1a_20261208T093023Z_1681117 `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/benchmark.py plan --priority p0 --dry-run --run-id stage1a_20261208T093023Z_1681117 `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python -m pytest -q -o cache_dir=/home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/work/stage1a_20261208T093023Z_1681117/pytest_cache --basetemp /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/work/stage1a_20261208T093023Z_1681117/tmp/scope /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/tests/test_scope_plan.py `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python -m pytest -q -o cache_dir=/home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/work/stage1a_20261208T093023Z_1681117/pytest_cache_adapter --basetemp /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/work/stage1a_20261208T093023Z_1681117/tmp/adapter_tests /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/tests/test_adapter.py `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python -m pytest -q -o cache_dir=/home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/work/stage1a_20261208T093023Z_1681117/pytest_cache_geometry --basetemp /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/work/stage1a_20261208T093023Z_1681117/tmp/geometry_tests /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/tests/test_geometry.py `
- `env CUDA_VISIBLE_DEVICES= /home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/scripts/replay_legacy.py --run-id stage1a_20261208T093023Z_1681117 `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python -m pytest -q -o cache_dir=/home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/work/stage1a_20261208T093023Z_1681117/pytest_cache_bridges --basetemp /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/work/stage1a_20261208T093023Z_1681117/tmp/bridge_tests /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/tests/test_bridges.py `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/scripts/verify_assets.py --run-id stage1a_20261208T093023Z_1681117 `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/scripts/verify_dependencies.py --run-id stage1a_20261208T093023Z_1681117 `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/scripts/archive_sources.py --run-id stage1a_20261208T093023Z_1681117 `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python -m compileall -q /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/adapters /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/eval_pipelines /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/reporting /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/scripts /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/tests /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/access_policy.py /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/audit.py /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/benchmark.py /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/common.py /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/planning.py /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/server_guard.py `
- `bash -n /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/scripts/run_stage1a.sh `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/benchmark.py audit --help `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/benchmark.py plan --help `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/benchmark.py run --help `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/benchmark.py evaluate --help `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/benchmark.py report --help `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python -m pytest -q -o cache_dir=/home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/work/stage1a_20261208T093023Z_1681117/pytest_cache --basetemp /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/work/stage1a_20261208T093023Z_1681117/tmp/final_1705683 /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/tests `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/benchmark.py run --plan tp_dev_smoke9 --models s832 --gpus auto --shard-size 2 --verify-resume --resume --run-id stage1a_20261208T093023Z_1681117 `
- `env CUDA_VISIBLE_DEVICES= /home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/benchmark.py evaluate --plan tp_dev_smoke9 --models s832 --protocol r0 --cache-only --run-id stage1a_20261208T093023Z_1681117 `
- `env CUDA_VISIBLE_DEVICES= /home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/benchmark.py evaluate --plan tp_dev_smoke9 --models s832 --protocol u5 --cache-only --run-id stage1a_20261208T093023Z_1681117 `
- `env CUDA_VISIBLE_DEVICES= /home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/benchmark.py evaluate --plan tp_dev_smoke9 --models s832 --protocol m10k_space --cache-only --run-id stage1a_20261208T093023Z_1681117 `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/scripts/scope_receipt.py --run-id stage1a_20261208T093023Z_1681117 `
- `env CUDA_VISIBLE_DEVICES= /home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/benchmark.py report --run-id stage1a_20261208T093023Z_1681117 `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/scripts/candidate_identity.py --run-id stage1a_20261208T093023Z_1681117 `
- `env CUDA_VISIBLE_DEVICES= /home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/scripts/verify_report.py --run-id stage1a_20261208T093023Z_1681117 `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python -m compileall -q /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/adapters /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/eval_pipelines /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/reporting /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/scripts /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/tests /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/access_policy.py /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/audit.py /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/benchmark.py /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/common.py /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/planning.py /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/server_guard.py `
- `bash -n /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/scripts/run_stage1a.sh `
- `env CUDA_VISIBLE_DEVICES= /home/gpudev02/miniconda3/envs/slim-bw/bin/python -m pytest -q -o cache_dir=/home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/work/stage1a_20261208T093023Z_1681117/pytest_cache --basetemp /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/work/stage1a_20261208T093023Z_1681117/tmp/verified_1709155 /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/tests `
- `env CUDA_VISIBLE_DEVICES= /home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/scripts/verify_dependencies.py --run-id stage1a_20261208T093023Z_1681117 `
- `env CUDA_VISIBLE_DEVICES= /home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/scripts/candidate_identity.py --run-id stage1a_20261208T093023Z_1681117 `
- `/home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/scripts/scope_receipt.py --run-id stage1a_20261208T093023Z_1681117 `
- `env CUDA_VISIBLE_DEVICES= /home/gpudev02/miniconda3/envs/slim-bw/bin/python /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark/scripts/verify_report.py --run-id stage1a_20261208T093023Z_1681117 `

## 状态与证据

- STAGE_1A_CORE　PENDING_SERVER_GPU
- DUAL_GPU　DUAL_GPU_PENDING
- LEGACY_REPLAY　VERIFIED
- HLOC_INTEGRATION　BLOCKED_DEPENDENCY
- DF_SFM_INTEGRATION　BLOCKED_DEPENDENCY

受保护代码 Git 状态一致 True，逐项复核 11 个历史入口，变化 0。

分阶段日志、实际时间和退出码见 [命令明细](results/stage1a_20261208T093023Z_1681117/commands.tsv)。GPU 调度或缺本轮缓存的 75 表示资源待验。运行详情见 [中文报告](results/stage1a_20261208T093023Z_1681117/BENCHMARK_REPORT.md)。
