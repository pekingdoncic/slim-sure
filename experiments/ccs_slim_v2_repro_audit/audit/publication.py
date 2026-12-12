"""Chinese publication generated solely from the paired experiments and archived provenance."""
import importlib.metadata
from pathlib import Path
import sys

import cv2
import numpy as np
from .common import ROOT, CACHE, ON, OFF, SIX, DEPLOY, TP, read, write, sha, atomic, csvfile
from .audit_1029 import CLASSES


def fmt(x, n=3):
    return "N/A" if x is None else f"{x:.{n}f}"


def tab(header, rows):
    return ["| "+" | ".join(header)+" |","|"+"|".join("---" for _ in header)+"|",
            *["| "+" | ".join(str(Cell) for Cell in row)+" |" for row in rows]]


def protocol_info(inputs, solver):
    position=ROOT/"experiments/lowtex_pro5000_hr_aug/evaluation/pose.py"
    native=ROOT/"utils/metrics.py"
    historical_pose=position.read_text()
    current_pose=(ROOT/"experiments/ccs_slim_v2_diag/diag/metrics.py").read_text()
    if "cv2.setRNGSeed(66)" not in historical_pose or "cv2.setRNGSeed(66)" not in current_pose:
        raise ValueError("Expected historical and current solver seeding call sites")
    for key in ('method=cv2.RANSAC','cv2.findEssentialMat','cv2.recoverPose'):
        if key not in native.read_text():raise ValueError("Solver call path changed")
    old=read(inputs.v1/"server_preflight.json")
    p2=inputs.freeze["models"]["P2"]
    p4source=inputs.run["science"]["solver_sha"]
    try:pose_lib=importlib.metadata.version("poselib")
    except importlib.metadata.PackageNotFoundError:pose_lib=None
    official=CACHE/"opencv_4_11_sources.json"
    from .thread_control import collect
    from .provenance import frozen_source
    return dict(thread_control=collect(inputs),frozen_source=frozen_source(inputs),solver_sha=sha(native),historical_p4_solver_sha=p4source,
        pose_wrapper_sha=sha(position),threshold_px=0.5,confidence=0.99999,max_iters="OpenCV default; 1000 for 4.11",
        historical_seed=66,diagnostic_seed=inputs.protocol["seed"],threads_at_load=solver.default_threads,
        controlled_threads=1,cv2=cv2.__version__,archived_diag_cv2=inputs.ident["hardware"]["opencv"],
        historical_p2_opencv_distribution=old.get("dependencies",{}).get("opencv-python"),
        historical_threads=None,historical_binary_sha=None,poselib=pose_lib,poselib_used=False,
        numpy=np.__version__,p2_eval_precision=p2["precision"],hardware=inputs.ident["hardware"],
        opencv_upstream=read(official) if official.is_file() else {},
        p4_sha=inputs.ident["checkpoint_sha"]["p4_v2"],p2_sha=inputs.ident["checkpoint_sha"]["P2"])


def report(out, inputs, args, failures, flips, lhg, repro, protocol):
    order=repro["paired_order"]
    def overall(data):return next(x for x in data if x["scope"]=="overall" and x["metric"]=="delta")
    stable,permuted=overall(lhg["summary"]),overall(order)
    info=lhg["concentration"]
    names={ON:"K16 / 0.1 / LHG 开",OFF:"K16 / 0.1 / LHG 关",SIX:"K6 / 0.1",DEPLOY:"K6 / 0.2"}
    counts={c:{r["category"]:r["count"] for r in failures if r["config"]==c} for c in names}
    default=counts[ON]
    lines=["# 1029 失败、LHG 稳定性与历史复现", "",
        f"输入来自开发诊断 `{inputs.diag.name}`。对 Texture-Poor 的 300 对和 MegaDepth 的 256 对均采用原始顺序与场景等权 AUC@10，计分范围 0–100。两个模型的历史指标均由所选逐对账本重新计算。",
        "", "## 1　1029 的 100 对图像", ""]
    lines+=tab(["配置","匹配少于 5","求解失败","仅旋转超 10°","仅平移超 10°","双超 10°","成功 ≤10°"],
               [[names[c],*[counts[c][k] for k in CLASSES]] for c in names])
    lines+=["",f"在默认 P4 中，共 {default['insufficient_matches']} 对点数不足、{default['solver_failed']} 对在点数足够时求解失败。"
           f"平移角超标 {default['trans_fail_only']+default['both_fail']} 对，旋转角超标 {default['rot_fail_only']+default['both_fail']} 对。"
           f"其中 {default['both_fail']} 对两个角度均超标，{default['success_le10']} 对满足双角度门限。"]
    joint=next(x for x in failures if x["config"]==ON and x["category"]=="both_fail")
    if joint["count"]:
        lines+=["",f"默认模型中双超门限的 {joint['count']} 对仍输出中位 {joint['median_n_matches']:.0f} 个匹配，"
                f"Sampson 合格比例的中位数仅 {100*joint['median_epi']:.2f}%，旋转与平移角的中位误差分别为 "
                f"{joint['median_rotation_error']:.2f}° 和 {joint['median_translation_error']:.2f}°。这批匹配的几何一致性很低。"]
    for first,second in ((ON,OFF),(DEPLOY,ON)):
        fs=[row for row in flips if row["first"]==first and row["second"]==second]
        lines+=["",f"{names[first]} 对 {names[second]} 有 {len(fs)} 对跨过 10° 门限，前者独胜 {sum(x['winner']==first for x in fs)} 对，后者独胜 {sum(x['winner']==second for x in fs)} 对。"]
    lines+=["","Sampson 合格比例在原图坐标按 1 px² 计算。各失败类的匹配数、Sampson 比例和有效角度中位数见 [1029_failure_breakdown.csv](1029_failure_breakdown.csv)，空类留空。逐对误差与翻转分别见 [1029_pairs.csv](1029_pairs.csv) 和 [1029_flips.csv](1029_flips.csv)。",
            "","## 2　LHG 在固定匹配上的收益",""]
    lines+=tab(["场景","LHG 开均值","LHG 关均值","配对差均值","差值样本 SD","差值最小 / 最大","严格胜种子"],
               [[scope,*[fmt(next(x["mean"] for x in lhg["summary"] if x["scope"]==scope and x["metric"]==k)) for k in ("r1","r0","delta")],
                 fmt(q["std"]),fmt(q["minimum"])+" / "+fmt(q["maximum"]),f"{q['r1_wins']}/{q['seeds']}"]
                for scope in ("overall",*TP) for q in lhg["summary"] if q["scope"]==scope and q["metric"]=="delta"])
    lines+=["",f"原生顺序下，净正贡献 {info['positive']} 对、净负贡献 {info['negative']} 对、零贡献 {info['zero']} 对。净差为 {info['net']:+.4f} 分。"
            f"前三对与前五对的正贡献分别是净差的 {fmt(info['top3_net_pct'],1)}% 和 {fmt(info['top5_net_pct'],1)}%，"
            f"占全部正贡献的 {fmt(info['top3_positive_pct'],1)}% 和 {fmt(info['top5_positive_pct'],1)}%。扣除前五对的已分配贡献，余量 {info['remaining5']:+.3f} 分。",
            "", "下表给出各对在全队列场景等权 AUC 上的平均贡献差（分）。"]
    lines+=tab(["排名","场景","pair ID","平均贡献差"],[[r["rank"],r["scene"],r["pair_id"],fmt(r["mean_delta"],4)] for r in lhg["top"]])
    lines+=["","逐对分摊使用原生排序梯形 AUC。误差小于 10° 的召回增量获得从其误差到 10° 的矩形面积及前一误差间隔的一半，同误差均分该半间隔。每场景按固定分母归一再跨场景等权。原生 AUC 在 10° 处使用左侧搜索，六类诊断使用 ≤10°。负贡献相抵时，正贡献占净差可超过 100%。",
        "",f"保持求解器种子 66，以相同规则配对打乱两组匹配输入顺序，LHG 差值均值 {permuted['mean']:+.3f} 分，"
        f"样本 SD {permuted['std']:.3f}，范围 {permuted['minimum']:+.3f} 至 {permuted['maximum']:+.3f}，正向 {permuted['r1_wins']}/{permuted['seeds']}。"]
    if abs(stable["span"])<1e-12:
        lines+=["","改变 OpenCV 全局种子所得原顺序 AUC 全部相同。该路径使用经典五点 RANSAC，OpenCV 4.11 的点集采样器每次调用从固定的局部 RNG 初始化。固定顺序的种子重复只检验这一调用口径。"]
    if info["net"]>0 and info["remaining5"]<=0:
        lines+=["","前五对的正贡献已覆盖全部净收益，原顺序的增益由少数临界对主导。"]
    elif info["net"]>0:
        lines+=["",f"前五对之外仍有 {info['remaining5']:.3f} 分净收益。观察到的贡献集中程度以上述净占比和全部正贡献占比为准。"]
    if permuted["minimum"]<0<permuted["maximum"]:
        lines+=["","点序对照出现正负翻转，当前证据不足以把原顺序的增益列作跨求解采样稳定的提升。"]
    elif permuted["r1_wins"]==permuted["seeds"]:
        lines+=["","实测的点序对照全部正向，当前开发队列支持方向稳定，适用范围为本组输入与求解设置。"]
    lines+=["","逐种子和逐对证据见 [lhg_multiseed_stability.csv](lhg_multiseed_stability.csv)、[lhg_multiseed_summary.csv](lhg_multiseed_summary.csv)、[lhg_pair_contributions.csv](lhg_pair_contributions.csv) 和 [lhg_order_control.csv](lhg_order_control.csv)。",
            "","## 3　历史漂移从何处出现",""]
    rows=repro["attribution"]
    lines+=tab(["模型 / 集合","历史 → 当前","差值","输入点数变化","位姿误差变化","原顺序种子 SD / 极差","固定种子打乱顺序范围","打乱 SD / 极差"],
        [[q["model"]+" / "+q["domain"],fmt(q["historical_auc"])+" → "+fmt(q["current_auc"]),fmt(q["observed_delta"]),
          f"{q['count_changed']}/{q['pairs']}",f"{q['error_changed']}/{q['pairs']}",fmt(q["solver_std"])+" / "+fmt(q["solver_span"]),
          fmt(q["order_min"])+" – "+fmt(q["order_max"]),fmt(q["order_std"])+" / "+fmt(q["order_span"])] for q in rows])
    lines+=["","表中打乱顺序时同时重排两个端点，求解器种子始终为 66。种子 66 用当前缓存精确复算了所有组的归档旋转角、平移角及失败状态（容差 1e−7°）。点数相同仍可能存在点坐标、配对或顺序的差异。"]
    lines+=["","代表子集按冻结 manifest 场景分层等距选取，每组最多 30 对。两个 FP16 进程分别打开和关闭 PyTorch 确定性算法，在同一对图像上连续前向两次。关闭模式为当前环境对照，历史环境以当时的实际留档为准。严格坐标相等要求两幅图的全部坐标逐行精确一致。"]
    lines+=tab(["组","模式","连续点数一致","连续有序坐标一致","连续分数一致","与现归档坐标一致","与历史点数一致","与历史位姿一致"],
        [[q["model"]+"/"+q["domain"],mode,*[f"{q[mode+'_'+k]}/{q[mode+'_pairs']}" for k in
         ("repeat_count_equal","repeat_coords_ordered_equal","repeat_score_equal","archive_coords_ordered_equal","historical_count_equal","historical_pose_equal")]]
        for q in rows for mode in ("deterministic_fp16","default_fp16") if q[mode+"_pairs"]])
    lines+=["","历史原始匹配可直接对照的对数为 "+", ".join(f"{q['model']}/{q['domain']} {q['historical_raw_pairs']}/{q['pairs']}" for q in rows)+"。"]
    for q in rows:
        if q.get("default_fp16_pairs"):
            pre="default_fp16_subset_"
            lines+=["",f"{q['model']}/{q['domain']} 的分层子集历史 AUC@10 为 {q[pre+'historical_pose']:.3f}，"
                    f"当次诊断 {q[pre+'current_pose']:.3f}，关闭确定性后的两次新前向分别为 "
                    f"{q[pre+'replay1_pose']:.3f} 和 {q[pre+'replay2_pose']:.3f}。此子集与全量分别计分。"]
        lines+=["",f"{q['model']} / {q['domain']} 中，点数已变的图像对承载 {q['count_change_group_delta']:+.3f} 分净漂移，等点数对承载 {q['equal_count_group_delta']:+.3f} 分。此分解按观察到的输入差异分组，不能用来分摊算法原因的百分比。"]
    for q in rows:
        inside=q["order_min"]<=q["historical_auc"]<=q["order_max"]
        lines+=["",f"{q['model']}/{q['domain']} 的历史 AUC 位于本次固定匹配、仅打乱点序所得范围"
                f"{'内' if inside else '外'}（{q['order_min']:.3f}–{q['order_max']:.3f}）。"]
        n=q.get("default_fp16_pairs",0)
        if n:
            lines+=["",f"关闭确定性算法时，{q['model']}/{q['domain']} 两次前向的坐标多重集合有 "
                    f"{q['default_fp16_repeat_point_multiset_equal']}/{n} 对完全一致。其中 "
                    f"{q['default_fp16_repeat_order_only']} 对只改变了坐标顺序。"]
    for q in rows:
        n=q.get("default_fp16_pairs",0)
        if not n:
            continue
        if q["default_fp16_historical_count_equal"]==q["default_fp16_historical_pose_equal"]==n:
            lines+=["",f"**{q['model']}/{q['domain']} 的主要证据指向前向执行口径。** 保持权重、图像、FP16 和求解器不变，"
                    f"关闭确定性算法并取消固定的 cuBLAS 工作区后，{n}/{n} 对复现历史点数和位姿误差。"
                    f"严格模式则 {q['deterministic_fp16_archive_coords_ordered_equal']}/{n} 对复现新归档坐标。"
                    "该实验一起切换了这两个设置，个别内核和两项设置各自的效应未分离。"]
        elif q["default_fp16_historical_pose_equal"]==0:
            lines+=["",f"**{q['model']}/{q['domain']} 的匹配生成已发生漂移。** 恢复默认 FP16 前向后，代表子集中历史位姿误差复现 0/{n} 对。"
                    "现有记录不足以把历史 AUC 差额主要归给某一个内核或单一设置；点序引起的求解差异另由配对实验量化。"]
    lines+=["","匹配点数在进入求解器前就已改变，直接证据将差异起点定位到匹配生成或有效点筛选。固定当次匹配与原点序的种子实验检验了求解器本身，打乱点序则量出了下游对输入顺序的敏感性。历史缺少原始坐标的组，无法逐对交换历史和当前输入来唯一分摊数值漂移，也无法仅凭重复结果定位到具体 CUDA 原子操作。",
            "","**论文主表应使用统一协议重新评估所有所列权重。** 当前三项历史数值适合带版本说明的历史对照，直接用作同口径主表行缺少输入等价证据。",
            "","### 求解器与历史证据",""]
    lines+=tab(["项目","历史 P4 / P2","当前诊断与本轮"],
       [["阈值 / 置信度","原图 0.5 px / 0.99999","相同"],
        ["最大迭代","调用未显式传入，取对应 OpenCV 缺省","4.11.0 经典 RANSAC 缺省 1000"],
        ["方法 / 求解种子","原生 findEssentialMat RANSAC + recoverPose，每对 setRNGSeed(66)","相同路径，另外按表中种子干预"],
        ["OpenCV","历史报告未锁定可核实的二进制版本，P2 preflight 的 opencv-python 分发项为空",f"诊断 {protocol['archived_diag_cv2']}，复核 {protocol['cv2']}"],
        ["线程数","历史逐进程值未登记",f"诊断原线程数未登记，本环境初始 {protocol['threads_at_load']}，并行求解每进程 1 线程"],
        ["PoseLib","两个历史方法走 OpenCV","求解路径未调用 PoseLib"],
        ["输入与精度","两个所选模型均按 R1216、FP16 评估","原图像素、各向缩放、半像素回映、有效域掩码"],
        ["实现身份","P4 冻结的原生求解器 SHA-256",protocol["solver_sha"]]])
    lines+=["","P2 的训练使用 BF16，所选评测调用使用 FP16。未保存的历史内参、逐图缩放或点序不能由当前相机重建证明逐字节相同。代表子集实际相机、缩放尺寸及重复前向坐标的最大绝对差保存在 [forward_repeat_pairs.csv](forward_repeat_pairs.csv)。[历史逐对差](historical_pair_differences.csv) 和 [求解器完整对照](solver_order_controls.csv) 可复核各表。",
        "","OpenCV 4.11 的 [默认迭代参数](https://github.com/opencv/opencv/blob/4.11.0/modules/calib3d/include/opencv2/calib3d.hpp#L2530)、[五点估计调用](https://github.com/opencv/opencv/blob/4.11.0/modules/calib3d/src/five-point.cpp#L487) 和 [RANSAC 局部随机源](https://github.com/opencv/opencv/blob/4.11.0/modules/calib3d/src/ptsetreg.cpp#L171) 对应这次核对的路径。",
        "","## v3 评测口径与下一步","",
        "1. 固定开发 manifest、图像顺序、权重和代码 SHA-256。锁定 GPU、驱动、Torch、CUDA、cuDNN、OpenCV 构建及线程数，保存输入图像、原始内参、原图尺寸、ResizePlan 和 GT 的身份。",
        "2. 使用 eval、batch=1、R1216 有效边 1200、FP16、固定模型种子 66、确定性算法、关闭 cuDNN benchmark、固定 TF32 设置和 CUBLAS_WORKSPACE_CONFIG=:4096:8。将两端原图坐标、置信度、原生索引与顺序 SHA 按对保存。新环境先检查代表子集连续前向的一致性。",
        "3. 主表固定原生匹配顺序、两端同步有效域过滤、原图 K、0.5 px、置信度 0.99999、经典 RANSAC 1000 次上限、OpenCV 单线程、每对 seed=66 和一次求解。保持 recoverPose 及角度算法相同。位姿失败进入固定分母，先算场景 AUC 再等权。逐对记录两个角度、状态和失败原因。",
        "4. 将预登记的配对点序扰动列为单独的敏感性分析，保存排列或其可再生身份。对候选和基线使用同一组点序生成规则，报告增益范围、贡献集中度和跨场景表现。1029 的改进优先用同一 100 对检查旋转、平移及联合失败的迁移。",
        "",f"历史参照为 {inputs.v2.name} 和 {inputs.v1.name}。本次只访问注册开发输入，所有新产物保存在复盘目录。"]
    if repro["profiles"]:
        env=next(x for x in repro["profiles"] if x["profile"]=="deterministic_fp16")
        idx=lines.index("## v3 评测口径与下一步")
        lines[idx:idx]=["",f"这次严格前向的设备为 {protocol['hardware']['name']}，PyTorch {env['torch']}、CUDA {env['cuda']}。"
                        f"cuDNN benchmark={env['benchmark']}，cuDNN deterministic={env['cudnn_deterministic']}，"
                        f"matmul TF32={env['matmul_tf32']}，cuDNN TF32={env['cudnn_tf32']}。", ""]
    source=protocol["frozen_source"]
    idx=lines.index("## v3 评测口径与下一步")
    lines[idx:idx]=["",f"P2 的冻结源码综合指纹核对结果为 {source['p2_match']}，共 {source['p2_files']} 项，"
                    f"包含实际调用的求解和评测实现。P4 所选权重在第 {source['p4_step']} 步，"
                    f"训练任务、权重内配置与运行登记的 {source['p4_config_fields']} 个字段完全一致的核对结果为 "
                    f"{source['p4_all_configs_equal']}。", ""]
    threads=protocol["thread_control"]
    pairs=sum(x["pairs"] for x in threads["paired"].values())
    unchanged=sum(x["equal"] for x in threads["paired"].values())
    extra=["",f"固定相同输入与 seed=66 单独比较 OpenCV 1 线程和环境初始 {threads['library_default_threads']} 线程，"
           f"{unchanged}/{pairs} 对得到逐角度完全相同的结果。安装的 headless 发行版为 {threads['headless_distribution']}，"
           f"当前二进制 SHA-256 为 {threads['binary_sha256']}，文件状态改变时间为 {threads['ctime_utc']}。"
           "该时间早于两次历史评估，历史程序使用同一环境路径。历史评测没有记录已加载二进制的哈希或实际线程数，版本变更缺乏直接证据。"]
    idx=lines.index("## v3 评测口径与下一步")
    lines[idx:idx]=extra+[""]
    atomic(out/"REPRO_AUDIT_REPORT.md",lambda stream:stream.write("\n".join(lines)+"\n"))



def republish():
    """Rebuild the Chinese report from certified numerical evidence without rerunning inference or pose."""
    import fcntl
    from datetime import datetime,timezone
    from .run import BASE, REPORTS, parse
    from .common import Inputs, git_outside
    from .isolate import restrict_writes
    from .solver import Solver
    from .verify import check

    args=parse()
    restrict_writes(BASE)
    with (BASE/"cache/run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=read(REPORTS/"status.json")
        if status["status"]!="COMPLETE":
            raise ValueError("A completed run is required")
        for name,checksum in status["sha256"].items():
            if sha(REPORTS/name)!=checksum:
                raise ValueError("Existing report artifact differs: "+name)
        before=git_outside()
        audit=read(REPORTS/"audit_summary.json")
        inputs=Inputs(args)
        if inputs.ident["identity"]!=status["diag_identity"]:
            raise ValueError("Input diagnosis identity mismatch")
        args.seeds=audit["seeds"]
        audit["protocol"]=protocol_info(inputs,Solver(args.seeds))
        report(REPORTS,inputs,args,audit["failures"],audit["flips"],audit["lhg"],audit["repro"],audit["protocol"])
        write(REPORTS/"audit_summary.json",audit)
        cert=check(REPORTS)
        for name,checksum in list(status["sha256"].items()):
            if name.endswith(".csv") and sha(REPORTS/name)!=checksum:
                raise AssertionError("Numerical table changed in report rebuild: "+name)
            status["sha256"][name]=sha(REPORTS/name)
        if before!=git_outside():
            raise AssertionError("Protected Git state differs")
        status["report_published_utc"]=datetime.now(timezone.utc).isoformat()
        write(REPORTS/"status.json",status)
        print(cert["status"],REPORTS/"REPRO_AUDIT_REPORT.md")


if __name__=="__main__":
    republish()
