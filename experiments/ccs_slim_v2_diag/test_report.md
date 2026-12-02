# 服务器 CPU 验收与 GPU 交接

用户指定本轮在服务器执行。CPU 离线验收使用训练环境 slim-bw，CUDA_VISIBLE_DEVICES 为空，PYTHONDONTWRITEBYTECODE 为 1。CPU fixtures 未加载真实权重。

| 项目 | 退出码 | 实际结果 | 日志 |
|---|---:|---|---|
| ① 协议、身份、指标 | 0 | 3 passed in 1.47s | [日志](acceptance/stage1.log) |
| ② 原生接线、阈值、选型 | 0 | 6 passed in 1.43s | [日志](acceptance/stage2.log) |
| ③ 时延、可见性与删除 | 0 | 9 passed in 1.48s | [日志](acceptance/stage3.log) |
| ④ 外部适配、断点与报告 | 0 | 11 passed in 1.40s | [日志](acceptance/stage4.log) |
| ⑤ 完整 CPU pytest | 0 | 17 passed in 1.71s | [日志](acceptance/pytest.log) |
| compileall | 0 | PASS | [日志](acceptance/compile.log) |
| bash -n | 0 | PASS | [日志](acceptance/syntax.log) |
| 启动脚本 --help | 0 | PASS | [日志](acceptance/help.log) |
| git status | 0 | PASS | [日志](acceptance/git.log) |

CPU fixtures 验证路由真实配置、原生 MNN 与阈值、细匹配置信度、阈值回放、截断回退、开发集样本边界、失败分母、极线几何、深度分类、计时分段、随机删点、三种外部状态和损坏回执重算。

受保护目录在 CPU 验收前后的 git status --short --untracked-files=all 完全相同。两次清单分别在 [开始](acceptance/protected_before.txt) 与 [结束](acceptance/protected_after.txt)。原先未跟踪的 ccs_slim_v2 代码已经存在。

GPU 结果按各模式自己的回执更新。[smoke](reports/smoke/DIAGNOSIS_REPORT.md) 与 [full](reports/full/DIAGNOSIS_REPORT.md) 的默认复现、真实 CUDA 计时、逐场景 AUC 和删除实验均独立于 CPU PASS。闭集测试为 NOT_RUN。

## PRO 5000 真实验收

协议 v2 的 [smoke 报告](reports/smoke/20261202T142533895674Z_2507a934/DIAGNOSIS_REPORT.md) 已完成，默认原版对照 PASS，8 对输入中有序输出差异数为 0。两种删除对照、K/阈值/Top-N、LHG 与实际 GPU 计时均产生了回执。三种外部模型由于本机缺少相应代码和权重为 SKIPPED。

[full 报告](reports/full/20261202T142647713575Z_523e631f/DIAGNOSIS_REPORT.md) 与 [进度](reports/full/20261202T142647713575Z_523e631f/status.json) 保存了本次全量运行的最终回执。

## 全量完成与独立核验

PRO 5000 上的 full 在北京时间 2026-12-03 00:08:24 结束，状态为 **COMPLETE_WITH_EXTERNAL_SKIPS**。覆盖 MegaDepth 开发集 256 对、Texture-Poor 验证集 300 对。读取同协议原版与诊断入口的 8 对逐对输出核验为 PASS。

北京时间 2026-12-03 00:08:42 完成独立数值核验，结果 **PASS**。共核对 19 个扫描配置、10564 份扫描逐对回执、768 份删除对照回执和 25 个 CUDA 计时窗口。[核验回执](reports/full/20261202T142647713575Z_523e631f/verification.json)；[最终报告](reports/full/20261202T142647713575Z_523e631f/DIAGNOSIS_REPORT.md)；[候选相对参照的差值](reports/full/20261202T142647713575Z_523e631f/candidate_comparisons.csv)。

全量运行结束后，在同一服务器隐藏 GPU 重跑 CPU 验收，得到 16 passed in 1.56s。compileall、bash -n、入口 --help 和 git status 全部以 0 退出。对比实验目录外的 git 状态与开始快照，差异数为 0；重新计算 92 个被记录的来源文件 SHA-256，均与运行身份相符。

JamMa、SURE 和 LoMa 缺少本机模型仓库，外部表记录为 SKIPPED。默认 P4 的开发集 AUC 与历史回执有差异，候选与 P3_v1 的配对比较采用本机复测数值。三个闭集均记录为 NOT_RUN。

## 报告文字复核

2026-12-03T00:11:33+08:00 在服务器修正了删点段落的均值和最高分表述。原有选择判据同时要求超过未删点结果与五个随机种子的最高值。修正后的报告分别列出这三项差值。smoke 和 full 的逐对指标、结果 JSON 和各数值表在重建前后的 SHA-256 完全一致，两个模式均再次通过独立核验。CPU 验收为 17 passed in 1.71s，含均值和最高分分居两侧的回归用例。

实验运行身份保留了当时的 92 个来源文件 SHA-256。91 份现有代码与原始记录一致，报告渲染器的测量版本保存在 [原始渲染器](acceptance/report_at_measurement.py.txt)。原始和发布版本哈希、两份报告及数值表的核对记录见[发布回执](acceptance/report_publication.json)。
