# CCS-SLiM v3

在服务器仓库根目录运行下列命令。入口优先使用显式的 `--python` 或 `SLIM_PYTHON`，该机器的默认环境为 `~/miniconda3/envs/slim-bw/bin/python`。每个 run 的配置、checkpoint 指针、样本账本和报告位于 `experiments/ccs_slim_v3/reports/<mode>/<run_id>/`。

## 手动启动 Short

```bash
cd /home/gpudev02/project/slim-sure_work
tmux new-session -d -s ccs_v3_short 'bash experiments/ccs_slim_v3/scripts/run_v3_pipeline.sh --mode short --gpu 0 --models fixed8,adaptive,adaptive_texdrop --vram-cap-gib 44.0 --run-id v3_short_01'
tmux attach -t ccs_v3_short
```

Short 首先完成冻结权重的完整 Dev 路由对照。每组分别从同一官方初始化训练 1,000 + 1,000 个更新。Smoke、Short、Medium、Full 的进度索引分别保存。`--skip-baseline-reval` 只读取校验通过的同协议基线与测速缓存，未命中的项目登记缺失。默认会补测。评估使用 66 号求解种子，成对排列敏感性在独立表中给出。

## 按 Short 的结果选择 Medium

下例复核 C−B。若要复核 B−A，模型列表改为 `fixed8,adaptive`，并使用独立 run ID；要复核 D−A，使用 `fixed8,fixed8_texdrop`。D 的手动 Short 在 A 已有同预算结果时可单独训练；需要同一张对照表时使用 A、D 的同 run 入口。

```bash
cd /home/gpudev02/project/slim-sure_work
tmux new-session -d -s ccs_v3_medium 'bash experiments/ccs_slim_v3/scripts/run_v3_pipeline.sh --mode medium --gpu 0 --models adaptive,adaptive_texdrop --vram-cap-gib 44.0 --run-id v3_medium_01'
tmux attach -t ccs_v3_medium
```

在原进程结束后恢复同一 Medium，可重复执行已提交更新之后的工作。

```bash
bash experiments/ccs_slim_v3/scripts/run_v3_pipeline.sh --mode medium --gpu 0 --models adaptive,adaptive_texdrop --vram-cap-gib 44.0 --run-id v3_medium_01 --resume-pipeline
```

## Full 的显式入口

仅在决定扩展预算后使用。Full 每模型 256,000 对曝光，Medium 为 128,000 对。以下命令可先加 `--check-config` 核对参数。

```bash
tmux new-session -d -s ccs_v3_full 'bash experiments/ccs_slim_v3/scripts/run_v3_pipeline.sh --mode full --gpu 0 --models adaptive,adaptive_texdrop --vram-cap-gib 44.0 --run-id v3_full_01'
```

## 恢复与复算

每次正式更新提交模型、AdamW、余弦时钟、随机状态和已消耗访问数。每个分辨率的 `last.json` 指向一个经 SHA-256 校验的 checkpoint 槽。R1216 从同组 R1024 的最后一次提交继续；每组最后一步为统一提名。训练使用原生 BF16。每次更新按当前分辨率与冻结阶段选择 RRU 激活保存策略。训练进程关闭 TorchScript 的运行时图优化，按 run 保存原生 Triton 的内核选择，并将已用配置写入新 checkpoint。CUDA grid-sample 反传的数值取决于硬件归约。干净推理采用确定性 FP16 与单线程 OpenCV。

同协议基线缓存包含实际加载的历史模型配置与原生后端身份。测速另校验设备、预热、重复数、实际样本及原始计时回执。首次使用新版本需要重评缺少这些身份的旧基线。汇总入口按组和阶段末 checkpoint 核对开发评测与测速。Short 的 B−P4_v2 保留差值与区间，标记为 `REFERENCE_ONLY`。

评测异常时在阶段目录的 `pair_coverage.json` 查看每个预期 pair 的状态与原因。边数超限会记录实际边数、立即停止本次评测并标注未执行的 ID。修复输入后可用原 run 恢复。显存估算超过进程上限会立即报错，共享 GPU 的临时空闲不足会等待。

```bash
PYTHONDONTWRITEBYTECODE=1 ~/miniconda3/envs/slim-bw/bin/python -m experiments.ccs_slim_v3.training.summarize_results experiments/ccs_slim_v3/reports/smoke/v3_smoke_01
bash experiments/ccs_slim_v3/scripts/run_v3_pipeline.sh --help
```

`order_sensitivity.csv` 中排列 -1 是原始顺序。排列 0 起为成对置换。六类迁移按 0→1 的 pair ID 计算；`1029_geometry.csv` 同时给出两套固定分母、极线合格点数、全部与合格点覆盖和达到双角度门限的对数。运行目录的 `training_routes.csv`、`texture_supervision.csv`、`v2_audit/`、`frozen_routes/` 及各模型 `probe/`、`speed/` 保留明细。
