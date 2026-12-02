# CCS-SLiM v2 开发研究报告

CPU 离线验收快照。五个历史模型的数值来自已冻结的开发记录。v2 的真实 Probe、Smoke、Medium、开发和测速均待服务器执行。

运行 cpu_offline，模式 medium，流水线状态 PENDING_ON_SERVER。
历史读取来源为 /home/gpudev02/project/slim-sure_work/experiments/lowtex_pro5000_hr_aug/reports/medium/medium_adapt_20261128T144231Z。各项权重、清单、样本覆盖及场景结果见 development_sources.json 与主表。
位姿 AUC 采用 0–100，归一化 AUC 乘 100。逐对失败保留在 AUC 分母。LT、Other 以每对固定源格 Recall 先场景内平均，再场景等权。
Texture-Poor 没有可靠稠密点 GT，逐场景位姿与 32 px 空间覆盖见 development_sources.json。

| model | origin | budget | resolution | rru | md_pairs | tp_pairs | md_auc10 | tp_auc10 | lt_pct | other_pct | pool_pct | halo_pct | median_ms | infer_reserved_gib |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P0 | imported | 0 | 1216 | 4 | 256 | 300 | 70.8254 | 1.1611 | 26.1952 | 43.4537 | 97.6894 | N/A | 120.7049 | 5.5664 |
| P1 | imported | 128000 | 1216 | 4 | 256 | 300 | 74.2886 | 2.0187 | 30.0976 | 47.6793 | 99.9919 | N/A | 134.8435 | 5.9375 |
| P2 | imported | 128000 | 1216 | 4 | 256 | 300 | 75.9576 | 1.7427 | 30.1950 | 47.7231 | 99.9919 | N/A | 136.6174 | 5.9180 |
| P3_v1 | imported | 128000 | 1216 | 4 | 256 | 300 | 74.6716 | 7.4734 | 25.6533 | 41.8749 | 87.6810 | 87.6810 | 146.3561 | 1.6777 |
| P4_v1 | imported | 128000 | 1216 | 4 | 256 | 300 | 72.5864 | 6.4407 | 26.5153 | 42.1857 | 87.5026 | 87.5026 | 177.2105 | 1.6973 |
| P3_v2 | PENDING_ON_SERVER | N/A | N/A | 2 | 0 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| P4_v2 | PENDING_ON_SERVER | N/A | N/A | 2 | 0 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## 配对差值

| comparison | lt_pct | lower_pp | upper_pp | other_pct | md_auc10 | tp_auc10 | median_ms | new_speed_R | old_speed_R | new_RRU | old_RRU |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P3_v2 - P1 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 1216 | N/A | 4 |
| P3_v2 - P2 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 1216 | N/A | 4 |
| P3_v2 - P3_v1 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 1216 | N/A | 4 |
| P3_v2 - P4_v1 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 1216 | N/A | 4 |
| P4_v2 - P1 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 1216 | N/A | 4 |
| P4_v2 - P2 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 1216 | N/A | 4 |
| P4_v2 - P3_v1 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 1216 | N/A | 4 |
| P4_v2 - P4_v1 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 1216 | N/A | 4 |
| P4_v2 - P3_v2 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

区间为单种子下 8 个开发场景的配对 bootstrap。P3_v2 相对旧 P3 同时更改 K、路由权重和 RRU。路由权重的独立效应仅由同轮 p3_route_ctrl 对照估计。

## 源格转换

| comparison | band | pairs | expected | den | added | added_rank1 | added_strict | added_success | rescued | lost | net | scene_equal_pp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P3_v1 same weights K8 -> K16 | lt | 0 | 256 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| P3_v1 same weights K8 -> K16 | other | 0 | 256 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| P3_v1 -> P3_v2 | lt | 0 | 256 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| P3_v1 -> P3_v2 | other | 0 | 256 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

每个救回源格在旧组均未成功；邻格对应的已有成功子点计入旧组。两端 NPZ 的 source、target 和 flags 可复核逐格结果。

## 工程门禁

P3 独立判定 INSUFFICIENT_EVIDENCE，P4 新增价值 INSUFFICIENT_EVIDENCE，资源 INSUFFICIENT_EVIDENCE，整体 INSUFFICIENT_EVIDENCE。

P3_v2 - P3_v1
低纹理 Recall 变化 N/A pp，95% 场景区间 [N/A, N/A] pp。正确边入池率变化 N/A pp，Other Recall 变化 N/A pp。MD / TP AUC@10 分别变化 N/A / N/A pp。
中位 matcher 延迟变化 N/A ms，推理峰值 reserved 变化 N/A GiB。同预算训练计算时间变化 N/A 秒，含评估与 Probe 的模型任务时间变化 N/A 秒。

P4_v2 - P3_v2
低纹理 Recall 变化 N/A pp，95% 场景区间 [N/A, N/A] pp。正确边入池率变化 N/A pp，Other Recall 变化 N/A pp。MD / TP AUC@10 分别变化 N/A / N/A pp。
中位 matcher 延迟变化 N/A ms，推理峰值 reserved 变化 N/A GiB。同预算训练计算时间变化 N/A 秒，含评估与 Probe 的模型任务时间变化 N/A 秒。

P4_v2 - P4_v1
低纹理 Recall 变化 N/A pp，95% 场景区间 [N/A, N/A] pp。正确边入池率变化 N/A pp，Other Recall 变化 N/A pp。MD / TP AUC@10 分别变化 N/A / N/A pp。
中位 matcher 延迟变化 N/A ms，推理峰值 reserved 变化 N/A GiB。同预算训练计算时间变化 N/A 秒，含评估与 Probe 的模型任务时间变化 N/A 秒。

全部时间差均为本轮与对应参照的实测差。共享设备负载、训练实际 microbatch 和 RRU 次数应与差值一同解读。N/A 表示当前资料不足以判断加速、延迟抵消或收益保留。

p3

| item | value | operator | limit | status |
|---|---|---|---|---|
| other_pct | N/A | >= | -0.5000 | INSUFFICIENT_EVIDENCE |
| md_auc10 | N/A | >= | -0.5000 | INSUFFICIENT_EVIDENCE |
| tp_auc10 | N/A | >= | -0.5000 | INSUFFICIENT_EVIDENCE |
| lt_pp | N/A | >= | 2.2700 | INSUFFICIENT_EVIDENCE |
| pool_pp | N/A | > | 0.0000 | INSUFFICIENT_EVIDENCE |

p4

| item | value | operator | limit | status |
|---|---|---|---|---|
| other_pct | N/A | >= | -0.5000 | INSUFFICIENT_EVIDENCE |
| md_auc10 | N/A | >= | -0.5000 | INSUFFICIENT_EVIDENCE |
| tp_auc10 | N/A | >= | -0.5000 | INSUFFICIENT_EVIDENCE |
| ci_lower_pp | N/A | > | 0 | INSUFFICIENT_EVIDENCE |

resources

| item | value | operator | limit | status |
|---|---|---|---|---|
| infer_reserved_gib | N/A | <= | 0.4000 | INSUFFICIENT_EVIDENCE |
| median_ms | N/A | <= | 1.1000 | INSUFFICIENT_EVIDENCE |

exploratory

| item | value | operator | limit | status |
|---|---|---|---|---|
| halo_95 | N/A | >= | 95 | INSUFFICIENT_EVIDENCE |
| historical_gain | N/A | >= | 0.8600 | INSUFFICIENT_EVIDENCE |
| reserved | N/A | <= | 2.2000 | INSUFFICIENT_EVIDENCE |
| latency | N/A | <= | 115 | INSUFFICIENT_EVIDENCE |

历史公共基准暴露与本轮执行分开记录。本轮正式域执行见 sealed_status.json。
下一步按门禁回执补齐缺失的开发证据或复验未达项。
