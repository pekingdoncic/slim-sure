# 局部特征匹配统一离线评测

早期验收入口 `run_stage1a.sh` 在 Stage 0 / 1A 的真实输入限定为冻结的 TP 开发九对。Aachen 只读取登记清单并逐张解码。该验收入口保持正式任务和训练封存。三模型正式评测使用下方单独授权的入口。各次运行在 `results/<run_id>/` 独立归档。

## 三模型正式评测脚本

`scripts/run_comparison3.sh` 用于服务器上已登记的 SURE、SLiM 和 CCS-SLiM v3 fixed8 R1216 第 8,000 步。它复用本轮冻结的图对、权重、运行目录与后端。调度和核验代码在 `scripts/comparison3/`。运行依赖本机的 `work/benchmark_assets/`、三组已登记的 `results/<run_id>/` 和相应的匹配缓存与几何结果。

```bash
cd /home/gpudev02/project/slim-sure_work/experiments/lfm_benchmark
bash scripts/run_comparison3.sh status            # 查看九组进度
bash scripts/run_comparison3.sh plan sure tp      # 预览 SURE 在 Texture-Poor 的各阶段命令
bash scripts/run_comparison3.sh run               # 续跑全部未完成阶段，最后核验并汇总
bash scripts/run_comparison3.sh run slim inloc    # 只续跑 SLiM 的 InLoc
bash scripts/run_comparison3.sh verify fixed8 eth # 只核验 fixed8 的 ETH3D
bash scripts/run_comparison3.sh report            # 九组齐备后重新核验并生成对比报告
```

参数顺序为操作、模型、数据集。模型可选 `sure`、`slim`、`fixed8`、`all`，数据集可选 `tp`、`eth`、`inloc`、`all`。两个筛选项默认都是 `all`，例如 `run all tp` 只续跑三种模型的 Texture-Poor。省略操作时默认显示进度。`report` 只接受全量。

`run` 在前台执行。调度器已占用运行锁时，脚本显示进度后退出。控制器空闲时，脚本跳过已完成的阶段，调用原有程序从已保存的分片、图包、场景或查询接续。单项完成后会自动核验。全量完成后还会生成报告。需要连续查看时可在另一个终端执行 `watch -n 30 bash scripts/run_comparison3.sh status`。

`verify` 使用 CPU 逐一核对输入清单、模型记录、分片 SHA-256、逐项评分及预测位姿。所选任务尚未全部完成时，`verify` 会核验已完成项并返回 3，`report` 会返回 3 并保留原报告。非法选项返回 64。脚本仅处理这三个数据集，InLoc 只生成本地位姿和统计，不对外提交。

本轮结果位于 [实时进度](results/comparison3_20261211_v1/COMPARISON.md)、[详细方法](results/comparison3_20261211_v1/METHODS.md) 和 [最终报告](results/comparison3_20261211_v1/FINAL_COMPARISON.md)。

## 在目标服务器运行早期 Stage 1A 验收

通过既有 SSH 会话进入 SLiM 仓库。主机短名默认 `ai-px`，预设的 `LFM_EXPECTED_HOST` 由用户或管理员管理。主机、Linux、仓库和容器检查在打开数据前执行。使用服务器已有的 slim-bw 解释器。所有缓存、字节码、pytest 临时文件及日志归入本目录。

```bash
export LFM_PYTHON="$HOME/miniconda3/envs/slim-bw/bin/python"
export PYTHONDONTWRITEBYTECODE=1
bash experiments/lfm_benchmark/scripts/run_stage1a.sh
```

一键脚本从 nvidia-smi 复核空闲设备。可通过 `LFM_SMOKE_GPUS` 指定已获准的物理卡，用 `LFM_SMOKE_MODEL=s832` 选择已核实的配置。单卡按两条逻辑 rank 串行运行。显式物理 UUID 映射为子进程中的 cuda:0。已有计算进程的设备保持空闲检查失败状态，脚本继续 CPU 项目并返回 75。

## 配置与访问

`configs/local.example.yaml` 是路径模板。仅本机的 `configs/local.yaml` 登记解释器、可信根和数据集专属映射。路径按 CLI、LFM 环境变量、本机映射、仓库默认值取值，覆盖仅接受已登记的规范根。数据集子路径相对数据根。权重身份、预处理、输入清单和实现哈希共同绑定缓存。

`benchmark.py` 提供 `audit`、`plan`、`run`、`evaluate`、`report`。静态计划用 `plan --priority p0 --dry-run --run-id <id>`。登记的其他模型及其环境见 `configs/methods.yaml`。Ours 最终权重状态为 PENDING_FREEZE。文献记录与运行结果分别保存。

## 中断恢复和缓存复算

```bash
B=experiments/lfm_benchmark
PY="$LFM_PYTHON"
"$PY" "$B/benchmark.py" run --plan tp_dev_smoke9 --models s832 --gpus auto --shard-size 2 --verify-resume --resume --run-id "$RUN_ID"
CUDA_VISIBLE_DEVICES="" "$PY" "$B/benchmark.py" evaluate --plan tp_dev_smoke9 --models s832 --protocol r0 --cache-only --run-id "$RUN_ID"
CUDA_VISIBLE_DEVICES="" "$PY" "$B/benchmark.py" report --run-id "$RUN_ID"
```

先对同一 `RUN_ID` 完成 audit。受控故障在已封存小分片后返回 86；也可使用 `--fail-after-first-shard` 与单独的 `--resume` 两次调用。续跑校验身份、工件 SHA 和分片成员。正常的双 rank 分配为 5 和 4 对，默认五个小分片。工作进程支持 `--rank` 和 `--world-size`，仅接受主控绑定的子清单。正式任务一律在打开清单前拒绝。

评测显式指定 run、模型、协议，可再提供 `--infer-hash`。缓存主键为两个规范化相对图像路径的 JSON 数组的 SHA-256。所有有效点保持行对应和原生顺序。派生 top-k、随机、空间及分数视图不改写 HDF5。原图 OpenCV 像素中心为整数，S832 的网络坐标按 `(p + 0.5) * [sx,sy]` 映射，两端独立使用实际 resize 尺寸并记录有效域。

`scripts/replay_legacy.py --run-id "$RUN_ID"` 从定向的历史档案读取原精度数组，在隐藏 GPU 的进程中复算。历史留存的有效点索引经过重新编号，转换文件保留独立的来源和 schema。重新报告只读取本轮账本。旧缓存的时间、显存和分数只作为历史测量值引用。合成桥接与官方后端验证结果见各轮 `third_party.json`。

## 证据

`results/<run_id>/BENCHMARK_REPORT.md` 展示逐对数值及文件索引。`test_report.md` 列出已归档的服务器验收回执。`legacy_evaluations/<eval_hash>/` 保存独立的历史分支。`evaluations/<eval_hash>/` 保存本轮新匹配的评测。仅当真实 GPU 前向、坐标、断点恢复、合并及零前向复算均有证据时，核心通过。
