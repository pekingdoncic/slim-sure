# CCS-SLiM v2

在仓库根目录激活 SLiM 的 Python 环境，运行下列入口。默认训练 p3_v2 和 p4_v2。每个模型独立载入官方 MegaDepth checkpoint，独立完成两段全部更新。CPU 验收记录见 `test_report.md`。预登记条件见 `protocol_frozen.md`、`gate.yaml` 和 `audit/frozen.sha256`。

```bash
bash experiments/ccs_slim_v2/scripts/run_v2_pipeline.sh --mode smoke --vram-cap-gib 44.0
tmux new-session -d -s ccs_v2_medium 'bash experiments/ccs_slim_v2/scripts/run_v2_pipeline.sh --mode medium --models p3_v2,p4_v2 --vram-cap-gib 44.0 --run-id v2_medium_01'
tmux attach -t ccs_v2_medium
```

退出 tmux 视图可按 Ctrl-b 再按 d。原进程退出后使用同一 run ID 续跑。

```bash
bash experiments/ccs_slim_v2/scripts/run_v2_pipeline.sh --mode medium --models p3_v2,p4_v2 --vram-cap-gib 44.0 --run-id v2_medium_01 --resume-pipeline
bash experiments/ccs_slim_v2/scripts/run_v2_pipeline.sh --mode short --models p3_route_ctrl,p3_v2 --router-topk 16 --vram-cap-gib 44.0
bash experiments/ccs_slim_v2/scripts/run_v2_pipeline.sh --help
```

| 模式 | R1024 更新 | R1216 更新 | 每个模型曝光 |
|---|---:|---:|---:|
| smoke | 10 | 10 | 320 |
| short | 1,000 | 1,000 | 32,000 |
| medium | 5,000 | 3,000 | 128,000 |
| full | 10,000 | 6,000 | 256,000，扩展预算 |

## 数据与配置

帮助、`--dry-run` 和 CPU 测试可离线执行。真实训练需要 Linux、受支持的 NVIDIA CUDA 环境、PyTorch、仓库的原生 Mamba/CUDA 依赖、官方权重及旧 PRO 轨道的冻结清单。默认从 `git rev-parse --show-toplevel` 查找仓库，读取 `ckpt/megadepth_19epochs.ckpt`、`data/megadepth`、`data/TexturePoorSfM_dataset`（或 `data/Texture-PoorSfMDataset`）。旧 PRO 的代码、清单和历史结果只读。训练索引首先对照官方名单和冻结哈希，缓存及每个 epoch 的确定性顺序写在 v2 内。R1216 / R1024 标定副本位于 `calibration/`。

| 参数 | 环境变量或默认值 |
|---|---|
| `--repo-root` | `SLIM_REPO_ROOT` 或 Git 根 |
| `--python` | `SLIM_PYTHON`，其次 `PYTHON`、当前 PATH 的 python |
| `--data-root`、`--texturepoor-root` | `MEGADEPTH_ROOT`、`TEXTUREPOOR_ROOT` |
| `--weights`、`--baseline-report` | `SLIM_WEIGHTS`、`SLIM_BASELINE_REPORT` |
| `--scannet-root`、`--scannet-index-root` | `SCANNET_ROOT`、`SCANNET_INDEX_ROOT`，正式域授权后使用 |
| `--gpu`、`--vram-cap-gib` | 已设置的 `CUDA_VISIBLE_DEVICES` 或 0，默认 44 GiB |
| `--models` | 逗号分隔，默认 `p3_v2,p4_v2`，`all` 增加只评测的 P0 和重新训练的 P1/P2 |
| `--router-topk`、`--lhg-max-delta` | 8/16/24（默认 16），1.5/2.0（默认 2.0） |
| `--log-every`、`--run-id` | 每 10 次更新，缺省使用 UTC 时间和随机后缀 |
| `--resume-pipeline`、`--eval-sealed-test` | 分别申请恢复、正式评测，两项独立 |
| `--dry-run` | 打印配置与预算，不创建运行或改写进度 |

CLI 优先于环境变量。数据与权重的相对路径基于仓库根。非标准布局可设置以下变量，其中路径代表用户的实际挂载点。

```bash
export SLIM_REPO_ROOT="$(git rev-parse --show-toplevel)"
export SLIM_PYTHON="$(command -v python)"
export MEGADEPTH_ROOT="${DATA_MOUNT}/megadepth"
export TEXTUREPOOR_ROOT="${DATA_MOUNT}/TexturePoorSfM_dataset"
export SLIM_WEIGHTS="${MODEL_MOUNT}/megadepth_19epochs.ckpt"
```

默认历史 run 为 `medium_adapt_20261128T144231Z`。优先导入 R1216 selected/after 的开发 JSON 和精确逐对记录，再读取效率 JSON、计时序列及冻结权重身份。历史开发专列用于辨认逐域聚合口径或作为有标签的缺项回退。独立导出的历史资料可用 `--baseline-report` 指向原生 run 报告目录，或 JSON 指针，例如 `{"report_dir":"bundle/report","output_root":"bundle/outputs/medium","run_id":"medium_adapt_20261128T144231Z"}`。相对路径基于指针文件。显式开发 CSV 可回填有明确开发标签的字段，仅凭汇总表无法做源格配对或准入判定。

## 显存、日志与恢复

真实 Probe 对每模型、每分辨率试探 2/4/8/16。每档使用独立进程和独立状态，以有效 batch 16 进行一次预热更新、一次冻结测量、一次解冻测量和开发验证切换。默认 full activation checkpointing。采用满足进程 cap、40 GiB reserved 目标和 10 GiB 整卡余量约束的最快档，吞吐相差 1% 内优先较大档。运行期间持续读取 CUDA allocator 与驱动进程显存。单因素 Short 使用相同初始权重、访问种子、预算及精度。任一模型需要 FP16 回退时，成对训练先测齐匹配精度。不会清理其他进程的资源。

进入 `experiments/ccs_slim_v2/` 后，可以查看以下文件。

```bash
cat reports/progress_medium.json
tail -f logs/medium/v2_medium_01/terminal.log
cat reports/medium/v2_medium_01/run.json
```

`outputs/<mode>/<run_id>/<model>/R*/` 保存独立探测结果、逐步训练日志、候选、last、best 和开发逐对记录。训练表的步时覆盖取数、计算和同步，训练任务墙钟另含验证与写盘。v1 的任务计时覆盖范围随历史阶段记录而定。运行记录包括精度、每档微批、各阶段实际吞吐和资源事件。OOM 或余量变化后，从已提交的 last 用较小档重放未提交访问。所有合法档不可用时退出 75，同 run 可重新 Probe。BBR 超限记录 pair ID、原始/去重边数及实际保留数，并报告失败。

关闭进程后显式指定 `--run-id ... --resume-pipeline`。省略 ID 时按同模式、同科学指纹查找。不兼容指纹会报错。配置、代码、官方权重、历史源、科学清单和协议哈希参与核验。更新提交后原子保存优化器、调度器、scaler、RNG、曝光游标及覆盖。上段 last 进入下一段，best 用于开发、测速和冻结。完成阶段的产物逐文件验 SHA-256，已完成训练的损坏产物移入该 run 的 `repairs/` 后重建。

## 报告、源格与正式域

`reports/<mode>/<run_id>/` 自动生成 `final_comparison.csv`、`final_comparison.md`、`FINAL_RESEARCH_REPORT.md`、`NEGATIVE_RESULTS.md`、`route_conversion.csv`、`gate_receipt.json`、`differences.csv`、`scene_bootstrap.json` 和 `development_sources.json`。中断后报告保留已有覆盖。在仓库根目录运行下列命令可以独立重建报告。

```bash
PYTHONDONTWRITEBYTECODE=1 python -m experiments.ccs_slim_v2.training.summarize_results --run-dir experiments/ccs_slim_v2/reports/medium/v2_medium_01
```

每份源格 NPZ 使用排序后的 source、对应几何 target 和冻结 threshold，flags 位 0–5 分别为 LT、halo、GT 入池、GT 排名第一、严格粗命中和最终成功。配对表给出两端的明细路径、逐对及 pooled 计数、先对内后场景等权的 Recall 差。LT/Other 使用百分数，差用 pp，位姿 AUC 为百分制。GT Rank 均值仅以实际入池正例为分母。全分辨率正式测速为 FP16、batch 1、100 对、预热 30 次、同步重复三轮，Smoke 子集单列。

`sealed_status.json` 逐域记录本轮执行状态。只有显式 `--eval-sealed-test`、P4 综合门禁 GO、完整开发、同预算参照和独立冻结复核全部满足才会访问正式 loader。通过同一 run 的 `--resume-pipeline --eval-sealed-test` 可补充授权。正式结果另存 `sealed_results.csv`。Smoke、Short 始终封存。CPU 验收不会创建真实 Smoke/Medium 进度。
