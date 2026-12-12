"""Rebuild the Chinese fixed8 report strictly from receipts in one registered run."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from server_guard import require_server
require_server()
from common import BASE,atomic,read_json,rundir,safe_name,table

NAMES={"md":"MegaDepth-1500","sn":"ScanNet-1500","hp":"HPatches","tp":"Texture-Poor SfM","eth":"ETH3D","aachen":"Aachen Day–Night v1.1","inloc":"InLoc"}
def report(out):
    request=read_json(out/"request.json")
    def optional(n):
        p=out/n
        return read_json(p) if p.is_file() else {}
    def scores(v):return " / ".join(f"{x:.2f}" for x in v)
    lines=["# CCS-SLiM v3 fixed8 七数据集评测","",f"权重为 R1216 第 8,000 步，SHA-256 为 `{request['weight_sha256']}`。训练归档标记为 `NO_GO`、`sealed_eligible=false`，本轮按用户授权打开正式测试集，成绩归属这份具名权重。",
           "",f"数据根目录为 `{BASE.parent.parent/'data'}`。本报告从运行 `{out.name}` 的回执生成。更新时间为北京时间 {datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S')}。",
           "","| 数据集 | 已完成匹配 / 计划图对 | 下游任务进度 | 实测指标（%） |","|---|---:|---|---|"]
    rows=[]
    wait=optional("gpu_wait_status.json")
    if wait and not wait.get("resolved_at_utc") and not (out/"tp_progress.json").is_file() and optional("eth_progress.json").get("done",0)<=wait["eth_committed_pairs"] and not (out/"eth_refined_metrics.json").exists():
        lines[4:4]=["","**PENDING_SERVER_GPU**　额外的 GPU 作业出现后，评测按原授权让出显存。已封存匹配，可在资源允许时续跑。下表的粗重建和精修列分别计数。[资源状态记录](gpu_wait_status.json)",""]
    for d,name in NAMES.items():
        progress=optional(d+"_progress.json");schedule=optional(d+"_schedule.json");metric=optional(d+"_metrics.json")
        total=schedule.get("rows",metric.get("cohort",0)); done=progress.get("done",0)
        tests=out/(d+"_pairs.csv");st="等待匹配";value="待生成"; key=""
        if d in ("md","sn") and metric:
            st=f"相对位姿解算 {metric['solved']}/{total}";key="AUC@5°/10°/20°";value=scores(metric["auc_pct"])
        elif d=="hp" and metric:
            st=f"单应性解算 {metric['original']['solved']}/{total}";key="原图 AUC@3/5/10 px";value=scores(metric["original"]["full_denominator_auc_pct"]["overall"])
        elif d in ("tp","eth"):
            m=optional(d+"_coarse_metrics.json");f=optional(d+"_refined_metrics.json"); n=840 if d=="tp" else 13
            st=f"粗重建已评分 {m.get('scored_units',0)}/{n}，两轮精修已评分 {f.get('scored_units',0)}/{n}";tests=out/(d+"_coarse_units.csv")
            if m:
                avg=m["macro_mean_pct"]
                if d=="tp":key="粗重建 AUC@3°/5°/10°";value=scores([avg["auc@"+str(x)] for x in (3,5,10)])
                else:
                    key="粗点云 Acc、Comp @1/2/5 cm"
                    value="Acc "+scores([avg["accuracy@"+str(x)] for x in (.01,.02,.05)])+"，Comp "+scores([avg["completeness@"+str(x)] for x in (.01,.02,.05)])
                if m.get("scored_units",0)!=n:value+="（仅已完成单元）"
            if f:
                fv=f["macro_mean_pct"]
                if d=="tp":
                    v2=scores([fv["auc@"+str(x)] for x in (3,5,10)])
                else:
                    v2="Acc "+scores([fv["accuracy@"+str(x)] for x in (.01,.02,.05)])+"，Comp "+scores([fv["completeness@"+str(x)] for x in (.01,.02,.05)])
                value+="<br>两轮精修 "+v2+("（仅已完成单元）" if f["scored_units"]!=n else "")
        else:
            m=optional(d+"_localization_metrics.json");q=optional(d+"_pose_progress.json");n=356 if d=="inloc" else 1015;tests=out/(d+"_localization_queries.csv")
            st=f"逐查询定位 {q.get('done',0)}/{n}"
            if m:st+=f"，PnP 成功 {m['pnp']}，检索回退 {m['fallback']}";value="官方阈值召回率待隐藏真值评分"
        lines.append(f"| {name} | {done:,} / {total:,} | {st} | {key} {value} |")
        rows.append(dict(dataset=d,name=name,model=request["model"],matched_pairs=done,planned_pairs=total,task=st,metric=key,value=value,
                         evidence=tests.name if tests.is_file() else ""))
    lines.extend(["","## 测试方法","",
        "每对图像以严格参数匹配方式加载同一个 fixed8 权重，以 FP16、batch 1 前向。长边缩放至 1,200 像素，右侧与底部补至 1,216 × 1,216。两张图像分别还原至原分辨率。匹配用原生 fine 坐标，置信度来自行、列 softmax 的乘积。几何估计从 HDF5 缓存读匹配，模型输入仅含图像与有效区域。详见 [权重与运行授权](request.json)。",
        "",
        "- **MegaDepth 和 ScanNet** 使用各自冻结的 1,500 个图对，每张图用自己的内参归一化坐标，经典 OpenCV RANSAC 求本质矩阵，阈值取 0.5 px 除以两端四个焦距的均值，置信度 0.99999，最多 1,000 次迭代。recoverPose 选择正深度内点最多的解，单对误差取旋转误差与消除平移方向符号歧义后角误差的最大值。固定原生点序与随机种子，失败图对留在分母。ScanNet 将原彩色图与公开 640 × 480 标定对齐。逐对明细见 [MegaDepth](md_pairs.csv) 和 [ScanNet](sn_pairs.csv)。",
        "- **HPatches** 使用 116 个序列，每个序列从首图指向另外 5 张。每对按置信度选前 1,000 个匹配，经典 RANSAC 以 3 px 拟合单应矩阵，比较估计变换与真值在源图四角的平均投影误差。另将点、真值矩阵和角点一起变换到短边 480 的坐标系后独立求解。两个尺度共享模型前向。见 [逐对记录](hp_pairs.csv) 和 [单张图像修复与核验](hp_repair.json)。",
        "- **Texture-Poor SfM** 使用 14 个测试场景，每场景各 20 个 5 图、10 图、20 图袋，共 840 袋，袋内穷举 68,600 个定向图对实例。相同场景、图像字节摘要、帧名、大小与方向完全一致时复用匹配，保留所有袋的评价权重，共 12,907 个独立图对。原图像素上 4 px 网格化匹配进入 DF-SfM 首阶段，给定内参，从零增量重建。使用作者的逐袋位姿 AUC 和袋均值，失败袋贡献零，未注册图对保留无穷误差。见 [正式分包](tp_schedule.json) 和 [作者重建配置](https://github.com/zju3dv/DetectorFreeSfM/blob/791a9f9cc8b3f137490c571abaec9c86ac8d60f0/hydra_configs/texturepoor_sfm/dfsfm.yaml)。",
        "- **ETH3D** 使用 13 个公开扫描场景、454 张去畸变 DSLR 图像，场景内穷举 9,222 对。在原图坐标以 8 px 网格化 fixed8 的 fine 匹配，固定已知相机内外参进行 DF-SfM 三角化。沿用作者的 12 px 极线验证和三角化设置，忽略仅两次观测的轨迹。用官方 ETH3D 评估器比较稀疏点云和对齐的激光扫描，按场景在 1/2/5 cm 报告 Accuracy、Completeness 与场景均值。见 [扫描真值清单](eth_gt_inventory.json) 和 [作者三角化设置](https://github.com/zju3dv/DetectorFreeSfM/blob/791a9f9cc8b3f137490c571abaec9c86ac8d60f0/hydra_configs/eth3d_tri/dfsfm.yaml)。",
        "- **Aachen v1.1** 对 6,697 张参考图用官方 covis20 清单，同一条无向数据库边采用发布清单首个方向，合计 88,952 条。每张查询依官方 NetVLAD 前 50 个参考图定位，824 张 Day 和 191 张 Night 共 50,750 对。以 1 px 全局字典把匹配写入 hloc，利用参考相机重新三角化数据库点，使用相同特征索引建立查询的 2D–3D 关系，执行 12 px PnP RANSAC。召回率阈值为 0.25 m/2°、0.5 m/5°、5 m/10°，Day/Night 分开。解算成功、使用第一候选相机的回退和隐藏真值评分分别记账。见 [冻结检索清单摘要](aachen_schedule.json) 和 [hloc 的 Aachen 流程](https://github.com/cvg/Hierarchical-Localization/tree/c13273bd0ecc2917a35910fd843712a1c6243193/hloc/pipelines/Aachen_v1_1)。",
        "- **InLoc** 使用 356 张 iPhone 查询与固定 NetVLAD top-40，共 14,240 对。按全局 1 px 索引对齐 2D 匹配，在数据库切片的 XYZcut 中插值并用扫描站配准矩阵转换到楼层坐标，再调用 hloc 的 48 px PnP RANSAC。公开地图包覆盖实际检索使用的全部 130 个扫描站，2,020 个不同参考视图，未对检索清单中的站点另作筛选。正式召回率按 DUC1/DUC2 和 0.25/0.5/1 m 配 10° 报告，论文记载 329 个经人工验证的查询参考位姿。本机记录 356 张的解算覆盖，官方阈值成绩需查询真值或官方评测回执。见 [地图矩阵核验](inloc_alignment_recovery.json) 和 [hloc 的 InLoc 求解器](https://github.com/cvg/Hierarchical-Localization/blob/c13273bd0ecc2917a35910fd843712a1c6243193/hloc/localize_inloc.py)。",
        "",
        "## 粗重建与两轮精修","",
        "DF_UNIFIED 表示在原图坐标重新量化 fixed8 生成的 fine 匹配。精修由 DF-SfM 自身的多视图网络执行，Texture-Poor 可更新相机与三维点，ETH3D 在固定相机的条件下更新三维点。全流程成绩以两轮精修后的独立回执为准。精修模型的固定服务器位置记在 [权重位置](df_refinement_resource.json)，并与 fixed8 的权重记录分开。[作者权重发布说明](https://github.com/zju3dv/DetectorFreeSfM/blob/791a9f9cc8b3f137490c571abaec9c86ac8d60f0/INSTALL.md)",
        "","## 分项结果和证据",""])
    verified=optional("df_refiner_strict_loading.json")
    if verified:
        lines+=["官方精修器已严格加载用户上传的模型。SHA-256 为 `"+verified["weight_sha256"]+"`，"+str(verified["network_tensors"])+" 个张量全部与原文件一致，其中 "+str(verified["backbone_tensors"])+" 个属于骨干网络。运行时直接加载这些完整张量，跳过会被覆盖的 S2DNet 初始权重下载。见 [文件校验](df_uploaded_weight.json) 和 [网络逐张量验证](df_refiner_strict_loading.json)。",""]
    probe=optional("df_refiner_cpu_inference_probe.json")
    if probe:
        lines+=["真实轨迹接口核验已在 CPU 完成。取 courtyard 的 "+str(probe["tracks_in_test_batch"])+" 条轨迹，按作者实现完成一次网络前向，得到 "+str(probe["refined_observations"])+" 个精修观测。正式场景成绩仍由完整两轮 GPU 精修和扫描评分给出。[独立核验回执](df_refiner_cpu_inference_probe.json)",""]
    if (out/"twoview_groups.csv").is_file():
        lines+=["两视图包含每个 MegaDepth 官方分桶和每个 ScanNet 场景的样本数、AUC、中位位姿误差与中位内点数。[分组数据](twoview_groups.csv)",""]
    event=optional("gpu_contention_observation.json")
    if event:
        lines+=["本轮曾因服务器出现额外 GPU 任务在 ETH3D "+str(event["preserved_eth_rows"])+" 对处封存进度。分片可原样接续，首页覆盖数反映最新落盘进度。[设备事件回执](gpu_contention_observation.json)",""]
    hp=optional("hp_metrics.json")
    if hp:
        lines+=["| HPatches 尺度 | 光照 AUC@3/5/10 px | 视角 AUC@3/5/10 px | 总体 |","|---|---|---|---|"]
        for k,t in (("original","原图"),("short480","短边 480")):
            v=hp[k]["full_denominator_auc_pct"];lines.append(f"| {t} | {scores(v['illumination'])} | {scores(v['viewpoint'])} | {scores(v['overall'])} |")
    lines+=["","## 数据可用性","",
        "| 数据集 | 服务器上的实际可用范围 |","|---|---|",
        "| MegaDepth | 5 个官方分桶各 300 对。按顺序核对图像名、内外参与配对重叠值，806 张实际使用的图可解码。 |",
        "| ScanNet | 已补齐公开的 1,500 对索引与相机内参，全部正式图对已读图并完成解算。 |",
        "| HPatches | 原始上传有一张截断的 v_grace/4.ppm。校验公开发布包并补齐该图后，580 对全部可用。 |",
        "| Texture-Poor SfM | 14 个测试场景的 840 袋都有图像、内参和位姿。训练、验证袋未计入正式分母。 |",
        "| ETH3D | 454 张去畸变图像可解码。原有相机标定可用，13 个场景所需的激光扫描与对齐文件已补齐。 |",
        "| Aachen v1.1 | 6,697 张参考图及完整参考地图可用，正式查询清单为 824 张白天和 191 张夜间。查询阈值召回率由基准真值判定。 |",
        "| InLoc | 原始上传的 9,972 个数据库视图均有 JPG 与 XYZcut。公开补充包覆盖正式 top-40 需要的 DUC1/DUC2 全部 130 个站点。其他三个楼层未出现在本次检索清单。 |",
        "","更早的原始上传审计见 [数据可用性原始报告](../dataset_readiness_20261210T012310Z_147471/DATASET_READINESS.md)，本次执行增加的索引与权重均放在评测目录。",
        "","## 复核与复算","",
        "在指定服务器的框架目录运行以下命令，可以从保存的 MegaDepth 匹配重新计算几何指标并刷新报告。",
        "","```bash","cd "+str(BASE),"RUN="+out.name,'PY="$HOME/miniconda3/envs/slim-bw/bin/python"','"$PY" fixed8_benchmark.py --run-id "$RUN" --domain md --phase score','"$PY" fixed8_report.py --run-id "$RUN"',"```"]
    for d,n in NAMES.items():
        receipts=[f for f in [d+"_metrics.json",d+"_coarse_units.csv",d+"_coarse_metrics.json",d+"_refined_metrics.json",d+"_localization_metrics.json",d+"_localization_queries.csv",d+"_poses.txt",d+"_binding.json",d+"_progress.json"] if (out/f).exists()]
        if receipts:lines+=["",n+"　"+" · ".join(f"[{f}]({f})" for f in receipts)]
    lines+=["","输入修复、原版工具提交与缓存摘要见 [固定版本](source_revisions.json)、[HPatches 恢复](hp_repair.json) 和 [框架单元测试](framework_tests_formal.log)。"]
    if (out/"TEXTURE_POOR_SFM_REPORT.md").is_file():
        lines.extend(["","Texture-Poor SfM 的输入完整性、实时逐袋覆盖量和同批图包三阶段对比见[专项报告](TEXTURE_POOR_SFM_REPORT.md)。"])
    dst=out/"BENCHMARK_REPORT.md"
    atomic(dst,"\n".join(lines)+"\n")
    table(out/"summary.csv",rows,["dataset","name","model","matched_pairs","planned_pairs","task","metric","value","evidence"])
    return dst
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run-id",type=safe_name,required=True)
    print(report(rundir(p.parse_args().run_id)))
