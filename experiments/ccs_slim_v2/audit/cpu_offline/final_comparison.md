# R1216 开发比较

AUC 使用百分制，LT、Other、入池和 halo 为百分数。N/A 的原因见证据列。P0 无训练预算，TP 无稠密点 GT，非 LHG 模型的残差不适用。

| model | origin | budget | resolution | rru | md_pairs | tp_pairs | md_auc10 | tp_auc10 | lt_pct | other_pct | pool_pct | halo_pct | median_ms | infer_reserved_gib |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P0 | imported | 0 | 1216 | 4 | 256 | 300 | 70.8254 | 1.1611 | 26.1952 | 43.4537 | 97.6894 | N/A | 120.7049 | 5.5664 |
| P1 | imported | 128000 | 1216 | 4 | 256 | 300 | 74.2886 | 2.0187 | 30.0976 | 47.6793 | 99.9919 | N/A | 134.8435 | 5.9375 |
| P2 | imported | 128000 | 1216 | 4 | 256 | 300 | 75.9576 | 1.7427 | 30.1950 | 47.7231 | 99.9919 | N/A | 136.6174 | 5.9180 |
| P3_v1 | imported | 128000 | 1216 | 4 | 256 | 300 | 74.6716 | 7.4734 | 25.6533 | 41.8749 | 87.6810 | 87.6810 | 146.3561 | 1.6777 |
| P4_v1 | imported | 128000 | 1216 | 4 | 256 | 300 | 72.5864 | 6.4407 | 26.5153 | 42.1857 | 87.5026 | 87.5026 | 177.2105 | 1.6973 |
| P3_v2 | PENDING_ON_SERVER | N/A | N/A | 2 | 0 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| P4_v2 | PENDING_ON_SERVER | N/A | N/A | 2 | 0 | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## 域与口径

| model | md_split | md_aggregation | md_auc5 | md_auc10 | md_auc20 | tp_split | tp_aggregation | tp_auc5 | tp_auc10 | tp_auc20 |
|---|---|---|---|---|---|---|---|---|---|---|
| P0 | dev | scene_equal | 56.7649 | 70.8254 | 81.0495 | dev | scene_equal | 0.6713 | 1.1611 | 2.7981 |
| P1 | dev | scene_equal | 60.6083 | 74.2886 | 83.9761 | dev | scene_equal | 1.1098 | 2.0187 | 3.9683 |
| P2 | dev | scene_equal | 62.2629 | 75.9576 | 84.9229 | dev | scene_equal | 0.6755 | 1.7427 | 3.4808 |
| P3_v1 | dev | scene_equal | 61.8187 | 74.6716 | 83.3173 | dev | scene_equal | 4.4350 | 7.4734 | 11.0669 |
| P4_v1 | dev | scene_equal | 60.6316 | 72.5864 | 81.6510 | dev | scene_equal | 4.3179 | 6.4407 | 10.3794 |
| P3_v2 | N/A | scene_equal | N/A | N/A | N/A | N/A | scene_equal | N/A | N/A | N/A |
| P4_v2 | N/A | scene_equal | N/A | N/A | N/A | N/A | scene_equal | N/A | N/A | N/A |

## 固定分母与精度

| model | lt_fixed_den | lt_pct | other_pct | lt_pooled_pct | other_pooled_pct | pool_pct | halo_pct | gt_rank | gt_rank_den | margin | margin_den | lt_precision_pct | lt_child_den | lt_epe_px |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P0 | 134360 | 26.1952 | 43.4537 | 21.5124 | 41.3187 | 97.6894 | N/A | 44.1021 | 131125 | -0.0298 | 131125 | 54.0808 | 64667 | 21.9862 |
| P1 | 134360 | 30.0976 | 47.6793 | 26.4759 | 44.9198 | 99.9919 | N/A | 32.8266 | 134359 | 0.2800 | 134359 | 62.3095 | 64453 | 16.4491 |
| P2 | 134360 | 30.1950 | 47.7231 | 26.5235 | 44.9490 | 99.9919 | N/A | 31.4530 | 134359 | 0.3092 | 134359 | 62.5126 | 64083 | 16.4592 |
| P3_v1 | 134360 | 25.6533 | 41.8749 | 21.6411 | 38.5020 | 87.6810 | 87.6810 | 4.7911 | 113978 | 0.8887 | 113978 | 61.7679 | 59218 | 24.3796 |
| P4_v1 | 134360 | 26.5153 | 42.1857 | 21.9731 | 38.7762 | 87.5026 | 87.5026 | 4.8460 | 113922 | 0.5431 | 113922 | 60.5713 | 59852 | 29.4443 |
| P3_v2 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| P4_v2 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## 图残差与推理成本

| model | delta_abs_sum | delta_count | delta_abs_mean | delta_saturated | delta_saturation_ratio | delta_sat_pct | params | speed_resolution | speed_rru | median_ms | p95_ms | infer_allocated_gib | infer_reserved_gib |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P0 | N/A | N/A | N/A | N/A | N/A | N/A | 5873675 | 1216 | 4 | 120.7049 | 190.6965 | 4.5007 | 5.5664 |
| P1 | N/A | N/A | N/A | N/A | N/A | N/A | 5873675 | 1216 | 4 | 134.8435 | 195.5655 | 4.8355 | 5.9375 |
| P2 | N/A | N/A | N/A | N/A | N/A | N/A | 5939246 | 1216 | 4 | 136.6174 | 195.8292 | 4.7450 | 5.9180 |
| P3_v1 | N/A | N/A | N/A | N/A | N/A | N/A | 5939246 | 1216 | 4 | 146.3561 | 160.4402 | 1.4178 | 1.6777 |
| P4_v1 | N/A | N/A | N/A | N/A | N/A | N/A | 5981167 | 1216 | 4 | 177.2105 | 193.4072 | 1.4454 | 1.6973 |
| P3_v2 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| P4_v2 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## 预算与训练成本

| model | budget | visits | visited_rows | unique_pairs | seeds | train_precision | eval_precision | micro_R1024 | micro_R1216 | train_R1024_pairs_s | train_R1216_pairs_s | train_R1024_s_step | train_R1216_s_step | training_compute_s | training_stage_wall_s | train_plus_eval_wall_s | training_peak_allocated_gib | training_peak_reserved_gib | training_peak_process_gib |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| P0 | 0 | N/A | N/A | N/A | N/A | N/A | float16 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 922.5408 | N/A | N/A | N/A |
| P1 | 128000 | 128000 | 128000 | 127379 | 66/166/266/366 | bfloat16/bfloat16 | float16 | 1 | 1 | 3.3608 | 3.1124 | 4.7607 | 5.1406 | 39225.5464 | 41542.3801 | 42629.1179 | 6.0756 | 8.0254 | 8.7949 |
| P2 | 128000 | 128000 | 128000 | 127379 | 66/166/266/366 | bfloat16/bfloat16 | float16 | 1 | 1/2/4 | 3.6934 | 3.0727 | 4.3320 | 5.2072 | 37281.8756 | 32336.0719 | 67458.5078 | 20.5258 | 20.9629 | 21.7363 |
| P3_v1 | 128000 | 128000 | 128000 | 127379 | 66/166/266/366 | bfloat16/bfloat16 | float16 | 2 | 2 | 4.1523 | 3.5644 | 3.8533 | 4.4888 | 32733.1649 | 35235.2653 | 36835.8035 | 12.6792 | 14.3672 | 15.1445 |
| P4_v1 | 128000 | 128000 | 128000 | 127379 | 66/166/266/366 | bfloat16/bfloat16 | float16 | 2 | 1 | 3.0889 | 2.1048 | 5.1799 | 7.6017 | 48704.3240 | 36539.4670 | 38013.6995 | 9.1465 | 10.4570 | 11.2344 |
| P3_v2 | N/A | N/A | N/A | N/A | 66/166/266/366 | N/A | float16 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| P4_v2 | N/A | N/A | N/A | N/A | 66/166/266/366 | N/A | float16 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |

## 可追溯性

| model | checkpoint_sha | initial_sha | manifest_sha | texture_sha | missing_reason |
|---|---|---|---|---|---|
| P0 | bdddcf3e673b60a5abf143ebfbc289f3ce821c08bff3f5369b69a49aca55f132 | bdddcf3e673b60a5abf143ebfbc289f3ce821c08bff3f5369b69a49aca55f132 | d1d96b41c959ead0974d3c8e67ababd0da5ed2845cf732fc5ae0bfdc3dd271e0 | 9f48896f4fe833373e4210e2b869080aa3882c8758d86bc85a91a45a2f2d3308 |  |
| P1 | a93b8674947b5868fb6ea86a5a7b677a81eabb2b7dd24b1c88662b28d6d4ef52 | bdddcf3e673b60a5abf143ebfbc289f3ce821c08bff3f5369b69a49aca55f132 | d1d96b41c959ead0974d3c8e67ababd0da5ed2845cf732fc5ae0bfdc3dd271e0 | 9f48896f4fe833373e4210e2b869080aa3882c8758d86bc85a91a45a2f2d3308 |  |
| P2 | a80e08e16dae596bc5eb442173e854ec9a202c9bc1ab3f6d7ba6c007cb820635 | bdddcf3e673b60a5abf143ebfbc289f3ce821c08bff3f5369b69a49aca55f132 | d1d96b41c959ead0974d3c8e67ababd0da5ed2845cf732fc5ae0bfdc3dd271e0 | 9f48896f4fe833373e4210e2b869080aa3882c8758d86bc85a91a45a2f2d3308 |  |
| P3_v1 | 99c835a72f283c866d7ec9b229cdd40b53206b0218d9be1415bf30de824b14ee | bdddcf3e673b60a5abf143ebfbc289f3ce821c08bff3f5369b69a49aca55f132 | d1d96b41c959ead0974d3c8e67ababd0da5ed2845cf732fc5ae0bfdc3dd271e0 | 9f48896f4fe833373e4210e2b869080aa3882c8758d86bc85a91a45a2f2d3308 |  |
| P4_v1 | e88f0181692445d3c4fb8b0782e182d4e4f10558a96f4b457138d2c891fb86c5 | bdddcf3e673b60a5abf143ebfbc289f3ce821c08bff3f5369b69a49aca55f132 | d1d96b41c959ead0974d3c8e67ababd0da5ed2845cf732fc5ae0bfdc3dd271e0 | 9f48896f4fe833373e4210e2b869080aa3882c8758d86bc85a91a45a2f2d3308 |  |
| P3_v2 | N/A | bdddcf3e673b60a5abf143ebfbc289f3ce821c08bff3f5369b69a49aca55f132 | d1d96b41c959ead0974d3c8e67ababd0da5ed2845cf732fc5ae0bfdc3dd271e0 | 9f48896f4fe833373e4210e2b869080aa3882c8758d86bc85a91a45a2f2d3308 | 未运行服务器 Probe、训练、开发评估与测速 |
| P4_v2 | N/A | bdddcf3e673b60a5abf143ebfbc289f3ce821c08bff3f5369b69a49aca55f132 | d1d96b41c959ead0974d3c8e67ababd0da5ed2845cf732fc5ae0bfdc3dd271e0 | 9f48896f4fe833373e4210e2b869080aa3882c8758d86bc85a91a45a2f2d3308 | 未运行服务器 Probe、训练、开发评估与测速 |
