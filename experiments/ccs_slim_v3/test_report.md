# CCS-SLiM v3 服务器工程验收

**PASS**　24 passed, 25 warnings in 24.91s。Smoke 共 60 次正式优化更新、960 对正式曝光。科学门禁 NOT_EVALUATED。

设备 NVIDIA RTX PRO 5000 72GB Blackwell，UUID 31322a38-9c6b-5cf1-ec8e-994a2bafd80b，驱动 595.91.07，PyTorch 2.7.1+cu128，CUDA 12.8，OpenCV 4.11.0。BF16 训练，确定性 FP16 推理。

| check | exit | seconds | attempt |
| --- | --- | --- | --- |
| compile | 0 | 0.140 | 20261203T060618Z |
| syntax | 0 | 0.000 | 20261203T060618Z |
| help | 0 | 0.340 | 20261203T060618Z |
| pytest | 0 | 26.110 | 20261203T060618Z |
| config_short | 0 | 0.370 | 20261203T042201Z |
| config_medium | 0 | 0.370 | 20261203T042201Z |
| config_full | 0 | 0.380 | 20261203T042201Z |
| smoke | 0 | 116.560 | 20261203T042201Z |
| native_training_trace | 0 | 20.610 | 20261203T060618Z |
| actual_transition_replay | 0 | 1.580 | 20261203T060618Z |
| baseline_cache | 0 | 3.040 | 20261203T060618Z |
| external_inventory | 0 | 1.210 | 20261203T060618Z |
| summary_rebuild | 0 | 3.500 | 20261203T060618Z |
| git_status | 0 | 0.020 | 20261203T060618Z |

稀疏 DS 在同边集与最终 logits 上与小图 masked-dense 前向、梯度容差分别为 atol=rtol=2e−6。受控 RRU 保留激活与重计算的两次输出逐位相同，梯度容差 rtol=1e−3、atol=2e−4。固定预算与随机配额、图层和真实 Conv-Mamba 梯度、BN 冻结、两次 RRU、真实灰度增强与几何、同分母 Sobel 和中断重放均已检查。

8/8 对的原生 v2 与 v3 K16 边集、Top-M、概率、有序坐标、置信度和位姿一致。独立进程逐位比较有序输出，归档匹配以 seed 66、1e−7° 容差重放。两个真实训练访问分别测得前向 1 次全边 DS、反传重算 0 次。

R1216 最初在 RRU 梯度重计算时出现张量元数据冲突。已保留两次原生 RRU 运算的中间激活，重新探档并从原 R1024 最后提交恢复。FP16 自动选核曾造成跨进程坐标漂移，现按合法训练访问 0 冻结 Triton 配置。旧输出归档在 engineering_replay/before_fp16_freeze，测评与测速均按新前向身份重做。

实际资源、逐步曝光和 CUDA Event 算子明细见资源表、阶段 records 与 v2_audit。Smoke 使用固定 2 个 MD 和 6 个 TP 对，1029 表同步列出相对 100/93 的真实覆盖。

补充任务开始时已有的工作树改动保留。封存域全为 NOT_RUN。Short、Medium、Full 已验证 CLI 解析与预算。

受保护目录的整体元数据哈希发生变化。两份旧 v2 运行遥测由本任务开始前已在运行的独立进程持续更新。两次观察期间，这两份文件的 mtime 均继续前移，其余受保护文件的元数据清单一致。原始哈希、修改目录及进程来源保存在 protected_writes.json。

| file | pid | script |
| --- | --- | --- |
| experiments/ccs_slim_v2/outputs/diagnostics/capacity60_v2_medium_01/state.json | 624954 | capacity_driver.py |
| experiments/ccs_slim_v2/outputs/diagnostics/speed_v2_medium_01/arms/p3_v2/R1024/full_1/attempt_01/memory.json | 1307791 | measure.py |

真实第 11 步重放的模型 max_abs=6.04615e-06，相对 L2=1.39479e-09；AdamW 状态相对 L2=5.42145e-06。逻辑样本、增强参数和学习率逐项匹配。

原生 BF16 训练追踪使用独立的合法访问，先预热同一图像对。各次 RRU 的实际激活策略记录如下。

| side | visit | pair | rru_storage | DS_forward | DS_backward |
| --- | --- | --- | --- | --- | --- |
| 1024 | 0 | 4638135 | full_native_recompute | 1 | 0 |
| 1216 | 1 | 5770353 | full_native_recompute | 1 | 0 |
