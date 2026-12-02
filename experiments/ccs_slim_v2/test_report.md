# CCS-SLiM v2 CPU 离线验收

验收在用户指定服务器的项目根目录执行。UTC 时间 2026-12-01T10:36:31.146710+00:00，Git HEAD 为 `7717760ca781c52cf78fc64976cf88976c031df9`。本次软件验收通过，52 passed in 2.76s。

## 环境与实际命令

解释器 `/home/gpudev02/miniconda3/envs/slim-bw/bin/python`，Python 3.10.22，PyTorch 2.7.1+cu128，pytest 9.2.0，Linux 6.8.0-149-generic x86_64。
`CUDA_VISIBLE_DEVICES=""`、`PYTHONDONTWRITEBYTECODE=1`，实测 `torch.cuda.is_available() == False`。XDG、Triton、Torch、Matplotlib 和临时目录均指向 v2 下的 .cache。

| 实际命令 | 退出码 | 用时（秒） | 记录 |
|---|---:|---:|---|
| `python -m compileall -q experiments/ccs_slim_v2` | 0 | 0.041 | [原始输出](audit/compileall.log) |
| `bash -n experiments/ccs_slim_v2/scripts/run_v2_pipeline.sh` | 0 | 0.005 | [原始输出](audit/bash_n.log) |
| `bash experiments/ccs_slim_v2/scripts/run_v2_pipeline.sh --help` | 0 | 0.050 | [原始输出](audit/help.log) |
| `python -m pytest -q -o cache_dir=experiments/ccs_slim_v2/.pytest_cache experiments/ccs_slim_v2/tests/` | 0 | 4.794 | [原始输出](audit/pytest.log) |
| `git status --short --untracked-files=all` | 0 | 0.022 | [原始输出](audit/end.status) |

## 实测覆盖

- CPU 网络夹具只替换依赖 CUDA 的 Conv-Mamba backbone。生产 CCFI、BBR、稀疏相关、Dual-Softmax、LHG、原生细相关、原生 RRU 和逐步损失均实际执行。P3_v2 与 P4_v2 在训练和推理均调用 RRU 两次，监督张量长度为 2。
- 验证了带 mask、空行、并列分数和去重的稀疏前向与梯度，路由与图分块等价，LHG 零初始化、输出边界、空分母、更新边统计，以及输出头受控更新后的图层、CCFI 和输入梯度。冻结阶段与解冻后的 backbone 梯度和 BN 状态均有断言。
- 1024/1216 非方形画布、1200 有效长边、内参反变换、投影、失败位姿计数及生产逐格文件均通过。临时 NPZ、图像和 HDF5 深度覆盖合法训练行、无向对身份、顺序与续取。
- 在生产训练循环中用 CPU 回归夹具模拟 10+10 次更新。第 4 步提交前中断，从第 3 步及游标 48 恢复。第 2 段从第 10 步的 last 开始，最终 20 步、320 次合成曝光。另用真实 AdamW、cosine、scaler 和随机状态验证恢复后参数逐元素一致。
- 临时报告夹具手算的五个 LT 源格中，新增正确边 3 个，新增边中最终成功 2 个。全体源格救回 2、丢失 1，净增 1。固定分母差为 20 pp。原组已由邻格成功的源格不重复计入救回。逐场景配对 CI、AUC 单位换算、缺失值、门禁边界和封存 loader 隔离均通过。
- 显存测试使用模拟快照和子进程回执，验证 44/40/10 GiB 三项约束、四档 Probe、吞吐并列规则与降精度原因。Shell 的测试子进程返回 37，入口原样返回 37 且日志连续追加。dry-run、指纹不符、防重入、损坏产物和模式隔离均通过。

## 修复与复验

首次编译发现训练汇总字典中一处错误插入的条件分支，已修正。首轮网络测试有 2 项错误地读取 GELU 的权重，已改为验证实际 RRU 输出卷积的非零梯度。完整套件曾有 1 项将路径扫描器本身的正则误认为主机目录，已改为匹配真实用户名字符并继续扫描测试文件本身。最终所有核心用例执行，零跳过。

## 保护范围和历史证据

起始 Git 状态为 0 条，结束状态共 54 条，全部位于 `experiments/ccs_slim_v2/`。受保护路径的 Git 状态差异、已跟踪文件 diff，以及开始时间后修改过的 v2 目录外文件/符号链接数均为 0。官方权重 SHA-256 为 `bdddcf3e673b60a5abf143ebfbc289f3ce821c08bff3f5369b69a49aca55f132`。现有修改保留，未提交仓库。
初末状态、环境及审计结果见 [起始状态](audit/start.status)、[结束状态](audit/end.status)、[保护检查](audit/protected.json) 与 [验收回执](audit/acceptance.json)。

历史 run `medium_adapt_20261128T144231Z` 的 P0/P1/P2/P3_v1/P4_v1 均找到 R1216 的 MD 256 对、TP 300 对、固定 100 对三轮测速及可校验 checkpoint。两域主比较均由该 run 的开发 JSON 与有开发标签的历史表核实为场景等权。原始 pooled 值另列。详见 [离线比较](audit/cpu_offline/final_comparison.md) 和 [研究报告](audit/cpu_offline/FINAL_RESEARCH_REPORT.md)。
协议与门禁已在读取 v2 成绩前冻结，SHA-256 见 [冻结记录](audit/frozen.sha256)。CPU 夹具不产生真实训练结果，离线研究回执为 INSUFFICIENT_EVIDENCE。

| 项目 | 本次实测状态 |
|---|---|
| PRO 5000 两分辨率真实显存 Probe 与最优 microbatch | PENDING_ON_SERVER |
| 默认两模型真实 Smoke、原生 Mamba 端到端梯度 | PENDING_ON_SERVER |
| 真实 Medium、开发位姿与低纹理收益、同权重 K8/K16 源格转换、延迟和显存 | PENDING_ON_SERVER |
| Texture-Poor 14 测试场景、MegaDepth-1500、ScanNet-1500 | NOT_RUN |

## 2026-12-01 服务器 Smoke 修复与复验

P3_v2 在 R1216、微批 16 的双线性上采样反向触发 CUDA 启动错误。两视图共 2,271,215,616 个输出元素，超过所用 PyTorch 2.7.1 CUDA 内核的有符号 32 位索引范围。v2 现在按批维拆分超界输入，继续使用相同的双线性插值。Probe 为已知启动错误保留退出码、完整调用栈和失败档位，其他档位继续独立实测。原运行第 10 步的检查点已通过原始 SHA-256 校验。由于代码指纹变化，修复后的 Smoke 在新编号下从官方权重重跑。[原运行](reports/smoke/20261201T104955Z_b2b955a3/run.json) · [CUDA 调用栈](outputs/diagnostics/20261201T104955Z_b2b955a3_op_20261201T111107Z/result.json) · [PyTorch 2.7.1 CUDA 源码](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/cuda/UpSampleBilinear2d.cu#L344-L365)

CPU 回归 59 项通过。RTX PRO 5000 上对两侧各 16 × 48 × 1216 × 1216 个 BF16 输出完成前后向，单位输出梯度对应的所有输入梯度均为 4。新 Smoke 的两个模型各完成 R1024 和 R1216 各 10 次正式更新，各有 320 次训练曝光，均观察到解冻后的主干梯度。四个阶段均选用微批 4、累积 4 次，两个开发子集的验证与精简测速通过。正式训练进程峰值显存为 21.94 GiB，最低整卡余量为 29.70 GiB。流水线退出码为 0，14 个阶段的 116 个产物哈希已核验。[CPU 测试](audit/pytest_probe_fix.log) · [原尺寸 GPU 验证](outputs/diagnostics/20261201T104955Z_b2b955a3_fixed_operator/result.json) · [运行记录](reports/smoke/20261201T104955Z_b2b955a3_probe_fix/run.json) · [Smoke 报告](reports/smoke/20261201T104955Z_b2b955a3_probe_fix/FINAL_RESEARCH_REPORT.md)
