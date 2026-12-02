# CCS-SLiM R1216 开发集推理诊断

在 SLiM Git 根目录运行。默认输入使用 v2_medium_01 和 medium_adapt_20261128T144231Z 的选中权重、冻结开发 manifest 和原始 v2 标定。PRO 5000 执行真实推理，所有 CPU 验收也在同一服务器上隐藏 GPU 执行。

```bash
bash experiments/ccs_slim_v2_diag/scripts/run_fast_diag.sh --mode smoke --gpu 0
bash experiments/ccs_slim_v2_diag/scripts/run_fast_diag.sh --mode full --gpu 0
bash experiments/ccs_slim_v2_diag/scripts/run_fast_diag.sh --mode full --gpu 0 --resume
```

每个模式分别在 `reports/<mode>/<run_id>/` 保存身份、明细、CSV 和报告。模式目录的 DIAGNOSIS_REPORT.md 指向最新一次运行。标准输出含进度、耗时和按已处理对数外推的 ETA，launcher 日志持续追加。使用 --resume 后会重新校验每份逐对回执和 NPZ 内容。崩溃留下的未提交文件在该对重算时替换。

## 输入与优先级

CLI 参数优先于同名环境变量，之后使用 Git 仓库和指定训练 run 的记录。--repo-root、--v2-run-dir、--v1-run-dir、--data-root、--texturepoor-root、--gpu、--mode、--python 对应 DIAG_REPO_ROOT、DIAG_V2_RUN_DIR、DIAG_V1_RUN_DIR、DIAG_DATA_ROOT、DIAG_TEXTUREPOOR_ROOT、DIAG_GPU、DIAG_MODE、DIAG_PYTHON。建议在原训练的 slim-bw 环境运行。未指定解释器时，脚本依次检查当前 Conda 环境、已安装的 slim-bw、仓库 .venv 和 python3。

外部方法各自支持 --jamma-dir / --jamma-weights / --jamma-python / --jamma-adapter，sure 和 loma 同理。环境变量为 JAMMA_DIR、JAMMA_WEIGHTS、JAMMA_PYTHON、JAMMA_ADAPTER，另两种使用 SURE_ 和 LOMA_ 前缀。--skip-external 明确跳过三个外部模型。默认只检查已知仓库位置和权重文件，解释器默认使用主进程的解释器。在独立子进程中运行原生模型，临时文件、缓存、模型下载缓存与工作目录均位于本实验目录。

## 数据与实际调用

- `diag/protocol.py` 只读取 megadepth_dev_pairs 和 texturepoor_val_pairs 两个注册 manifest，按文件原顺序先选 ID 后调用 load_record。全量 256 + 300，对应 8 × 32 和 3 × 100，smoke 2 + 6。数据身份绑定被访问的实际图像、深度、标定与有权读取的开发索引。原始索引与原生 no-SfM 派生索引字节不同，两份都取哈希，同时核对帧对、相机与图像名称。TP 只访问三个开发场景内明确列出的图像和相机。
- `models/matcher.py::CCSMatcher` 使用 v2 BoundedGraph 与 RRU-2。继承的 slim_wrapper.CCSMatcher.forward 依次调用 features、CCFI、BlockRouter、edge_logits、HypothesisGraph、dual_logp、select_mnn、fine correlation 和 RRU。切 K 更新 BlockRouter 实际读取的 router_topk，重新计算双向并集、Halo、去重和全部后续步骤。coarse_match_thres 默认 0.1，MNN 要求 logp 严格大于最大 logp 加 log(thr)，随后应用原生粗匹配数量上限。LHG 残差 0 在 BoundedGraph.out 的输出端将增量置零，保留图选择、消息聚合和全边归一化。
- 最终置信度复用 eval_hr.capped_indices 的 FP32 细级行列 softmax 乘积。同分以原生索引稳定排序。Top-N 只在两幅图有效域筛选和原图坐标回映后作用于 RANSAC 输入。按 K/图配置共享的阈值前缓存只存活一个图像对，固定真实样本对照失败会回退完整前向。Stage C 按前向配置复用带校验的完整匹配缓存。
- ResizePlan 的 R1216 有效长边为 1200，右下填充至 1216。原图坐标为网络坐标除以各轴缩放后减 0.5，内参使用相同半像素变换。原生 coarse_coord 是窗口左上角，几何归因在粗格中心 8×格索引 + 4 计算。细匹配归属其原生粗父节点，LT/Other 沿用 energy 和训练冻结阈值。
- 求解器 utils.metrics.estimate_pose 使用原图坐标、原图 K、0.5 px、0.99999，OpenCV 种子 66，每对一次。通过 relative_pose_error 保存转角与方向角，AUC 复用原生 pose.auc。失败一直保留在对应分母。新增 TP 极线诊断在原始像素空间计算平方 Sampson 距离，阈值为 1 px²。覆盖率按原图两侧分别计算，主表报告源侧 32 px 占用格比例。
- `diag/profile_latency.py` 与 `diag/bench.py` 从正常 matcher 独立执行无插桩和分段前向。v2 efficiency.benchmark 的固定等距 100 个开发 ID、30 次预热、三次重复用于 full。按一对一次前向在同一 CUDA 流记录事件，在结束时读数。P1 的 native_coarse 映射到粗匹配汇总阶段。细上采样归入 fine_rru，P4 图后全边归一化归入 LHG。该实现的基分数并未额外做一次全边 initial dual-softmax，不能为未调用的阶段赋值。清洁 matcher 计时排除求解器输入 Top-N、RANSAC、加载、H2D。
- 深度单位和差异容差复用各模型配置，方向 0→1。在 GT 投影处按 floor 采样目标深度。比可靠表面更深且超容差视为遮挡，比目标表面更浅且超容差视为未知。只在可见投影上计算原图 EPE。随机删除使用由 pair ID 与 0–4 五个种子派生的独立 NumPy RNG。
- 查阅服务器两份 checkout、已注册 Git 分支和低纹理协议后，未定位可运行的旧 36 对 Phase B 外部适配器。兼容显式 adapter 覆盖。内建接口对照 JamMa 的 demo/utlis.py、SURE 的 src/lightning/lightning_sure.py、LoMa 的 LoMa.match。外部匹配只输出原图匹配与变换，由诊断端采用同一求解器重算。历史旧样本只作背景。

外部适配器的命令为 `<python> <adapter.py> request.json`。请求给出有序图像路径、scene、pair_id、权重和输出目录。每对写入按请求 file 命名的 JSON 回执，包含 identity、payload 和 canonical JSON 的 SHA-256。payload 中 space=original_pixel、p/q 为 N×2 原图坐标、preprocess 为实际变换。完整接口示例见 diag/external_worker.py。缺依赖退出 78，运行错误退出非零并保留已完成对。模型输出少于五点照常进入位姿分母。

可从落盘的 results.json 和 status.json 重建报告：
```bash
CUDA_VISIBLE_DEVICES="" python -B -m experiments.ccs_slim_v2_diag.scripts.rebuild_diagnosis experiments/ccs_slim_v2_diag/reports/full/<run_id>
```
原始匹配在 pairs/，删除回执在 oracle_pairs/，计时原始配对观测在 timings/。源文件、权重、数据、求解器、环境和协议身份位于同一 run。闭集测试域始终记录 NOT_RUN。


## GPU 可复现性和历史比较

首轮 smoke 保留在独立 run。相同原版 matcher 在 CUDA 默认模式连跑两次，部分同分附近的粗匹配顺序发生变化，有的图像对中细匹配顺序也发生变化。原生重复试验逐对证据见 acceptance/native_repeat.json。协议 v2 在模型加载前统一设置 PyTorch deterministic algorithms、关闭 cuDNN benchmark、CUBLAS_WORKSPACE_CONFIG=:4096:8，并沿用训练的模型初始化种子和 OpenCV 求解种子。当前诊断所有模型和计时共用这一设置。原版与诊断入口的完整有序输出必须在指定容差内匹配。

同次运行内的可比性和历史复现分别记录。历史逐对差异列在 baseline_reproduction.json。遇到历史差异时，对同一次 full 的优胜行使用当前默认 P4 与同机重跑的冻结 P3_v1 作为直接参照。导入的历史表、GPU 负载及其计时环境单列保存。

外部原生接口的核对来源：[JamMa 推理示例](https://github.com/leoluxxx/JamMa/blob/24acce206cdd09f60465459d7112c83f09c75f15/demo/demo.py)、[SURE 推理模块](https://github.com/LSC-ALAN/SURE/blob/f702f618ebcf1b13c7c4344e91e56d2131ffc197/src/lightning/lightning_sure.py)、[LoMa 原图坐标匹配接口](https://github.com/davnords/LoMa/blob/ecc947d44ddc9d50387e887bbedc743d65ffac00/src/loma/loma.py)。

## 独立数值核验

在报告完成后可以独立重算逐对 AUC、两类删点与五个随机种子，以及 CUDA 分段加和。核验器还检查匹配文件 SHA、配置覆盖和每个计时窗口的重复次数，输出 verification.json。

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python -m experiments.ccs_slim_v2_diag.scripts.check_result experiments/ccs_slim_v2_diag/reports/full/<run_id>
```
