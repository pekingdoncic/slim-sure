"""Paired comparisons under exclusive use; use a reversed, held-out repeat for configuration selection."""
import math
import os
from statistics import mean, median

import capacity_study as capacity
import study

MATCH = ("model","side","checkpoint_sha","code","diagnostic_code","capacity_code","sample_order_sha",
         "effective","precision","start","end","warmup","measured","first_position","last_position",
         "device","torch_version","uuid")


def collect(model, mode, micro, cap, rep):
    case=f"g{cap}_b{micro}_{mode}"
    d=capacity.arm_dir(model,1216,case,rep)
    ptr=d/"outcome.json"
    if not ptr.is_file():
        return dict(status="PENDING")
    try:
        pointer=study.read(ptr)
        f=d/pointer["attempt"]/"result.json"
        x=study.read(f)
        if x["status"]!=pointer["status"]:
            raise ValueError("worker and queue receipt disagree")
        raw=str(f.relative_to(capacity.OUT))
        if x["status"]!="PASS":
            return dict(status=x["status"],error=x.get("error"),raw=raw,memory=x.get("memory",{}))
        mem=x["memory"]
        expected=dict(model=model,side=1216,micro=micro,repeat=rep,variant=mode,case=case,process_cap_gib=cap,
                      allocator_limit_gib=capacity.ALLOCATOR_LIMITS[cap],required_free_gib=capacity.HEADROOM,
                      accumulation=16//micro,effective=16,precision="bfloat16",warmup=study.WARMUP,
                      measured=study.MEASURE)
        if any(x[k]!=v for k,v in expected.items()) or pointer["exit_code"]!=0:
            raise ValueError("trial parameters or exit code mismatch")
        if (len(x["seconds"])!=study.MEASURE or not all(math.isfinite(v) and v>0 for v in x["seconds"])
            or x["end"]-x["start"]!=study.WARMUP+study.MEASURE or x["first_position"]!=x["start"]*16
            or x["last_position"]!=x["end"]*16-1):
            raise ValueError("invalid timing window or training cursor")
        if (mem["exclusive_samples"]<1 or mem["foreign_compute_seen"] or not 0<=mem["peak_process_gib"]<=cap
            or not 0<=mem["reserved_gib"]<=capacity.ALLOCATOR_LIMITS[cap]
            or not math.isfinite(mem["min_free_gib"]) or mem["min_free_gib"]<capacity.HEADROOM
            or mem["cap_gib"]!=cap or mem["allocator_limit_gib"]!=capacity.ALLOCATOR_LIMITS[cap]
            or mem["required_free_gib"]!=capacity.HEADROOM):
            raise ValueError("GPU telemetry is incomplete or out of budget")
        x=dict(x,uuid=mem["uuid"],raw=raw,seconds_per_update=mean(x["seconds"]),
               median_s=median(x["seconds"]),pairs_per_second=16/mean(x["seconds"]))
        if not all(x[k] for k in ("sample_order_sha","checkpoint_sha","diagnostic_code","capacity_code","uuid")):
            raise ValueError("missing comparison fingerprint")
        if not all(len(x[k])==x["end"]-x["start"] and all(math.isfinite(v) for v in x[k])
                   for k in ("losses","gradient_norms")):
            raise ValueError("incomplete numerical observations")
        return x
    except (ValueError,KeyError,TypeError,OSError) as exc:
        return dict(status="INVALID_RECEIPT",error=str(exc))


def matched(a,b):
    if a["status"]!="PASS" or b["status"]!="PASS":
        return dict(status="PENDING" if "PENDING" in (a["status"],b["status"]) else "UNAVAILABLE",
                    statuses=[a["status"],b["status"]])
    different=[k for k in MATCH if a[k]!=b[k]]
    if different:
        return dict(status="MISMATCH",fields=different)
    low,high=a["seconds_per_update"],b["seconds_per_update"]
    return dict(status="MEASURED",seconds_44=low,seconds_60=high,speed_ratio=low/high,
                seconds_saved_per_update=low-high,time_saving_percent=100*(1-high/low),
                max_loss_delta=max(abs(i-j) for i,j in zip(a["losses"],b["losses"])),
                max_gradient_norm_delta=max(abs(i-j) for i,j in zip(a["gradient_norms"],b["gradient_norms"])))


def best(profiles):
    all_rows=[r for cell in profiles.values() for budget in cell["arms"].values() for r in budget]
    if any(x["status"]=="PENDING" for x in all_rows):
        return dict(status="PENDING")
    successes=[x for x in all_rows if x["status"]=="PASS"]
    if successes and any(any(r[k]!=successes[0][k] for k in MATCH) for r in successes[1:]):
        return dict(status="MISMATCH",reason="successful trials do not share identical inputs or hardware")
    winners={}
    for cap in ("44","60"):
        candidates=[(cell["arms"][cap][0]["seconds_per_update"],cell["arms"][cap][0]["memory"]["peak_process_gib"],key)
                    for key,cell in profiles.items() if cell["arms"][cap][0]["status"]=="PASS"]
        if not candidates:
            return dict(status="UNAVAILABLE",reason=f"no successful first repeat at {cap} GiB")
        winners[cap]=min(candidates)[2]
    low=profiles[winners["44"]]["arms"]["44"][1]
    high=profiles[winners["60"]]["arms"]["60"][1]
    result=matched(low,high)
    result["selected_on_first_repeat"]=winners
    result["fixed_formal_setting_vs_60"]=matched(profiles["b4_full"]["arms"]["44"][1],high)
    return result


def metric(rows,key):
    x=[r for r in rows if r["status"]=="PASS"]
    if len(x)!=2:
        return " / ".join(r["status"] for r in rows)
    if key=="seconds":
        return " / ".join(f"{r['seconds_per_update']:.3f}" for r in x)
    combine=min if key=="min_free_gib" else max
    return f"{combine(r['memory'][key] for r in x):.2f}"


def render():
    state_path=capacity.OUT/"state.json"
    state=study.read(state_path) if state_path.is_file() else dict(status="REGISTERED")
    summary=dict(updated=study.now(),state=state,models={})
    lines=["# R1216 独占显卡 44 / 60 GiB 预算对照","",f"队列状态为 `{state['status']}`。","",
           "44 GiB 和 60 GiB 均为驱动观测的训练进程预算。两组为 CUDA 上下文等开销留出 4 GiB，各自的 PyTorch 预留目标为 40 / 56 GiB，并持续要求整卡至少剩余 10 GiB。发现其他 GPU 计算进程会让出设备，该次尝试不计入速度比较。","",
           "P3_v2 与 P4_v2 分别从自己的 Medium R1024 第 5000 步 checkpoint_last 开始，使用同一段 R1216 图像对、BF16 和等效 batch 16。每种配置预热 3 步，计时 20 个真实解冻更新，含指标回传与检查点写盘。相同微批和重算策略在两个预算下相邻测量，第二轮将顺序反转。",""]
    for model in study.MODELS:
        result={"profiles":{}};summary["models"][model]=result
        lines+=["## "+model,"","| 微批 | 重算 | 44 GiB 秒/步（两轮） | 60 GiB 秒/步（两轮） | 同配置速度比（两轮） | 进程峰值 44 / 60 GiB | 最低整卡余量 44 / 60 GiB |",
                "|---:|---|---|---|---|---|---|"]
        for mode,micro in capacity.PROFILES:
            arms={str(cap):[collect(model,mode,micro,cap,rep) for rep in (1,2)] for cap in capacity.ALLOCATOR_LIMITS}
            comparisons=[matched(a,b) for a,b in zip(arms["44"],arms["60"])]
            result["profiles"][f"b{micro}_{mode}"]=dict(arms=arms,paired=comparisons)
            ratios=" / ".join(f"{v['speed_ratio']:.3f}×" if v["status"]=="MEASURED" else v["status"] for v in comparisons)
            def paired_memory(key):
                return " / ".join(metric(arms[c],key) if all(r["status"]=="PASS" for r in arms[c]) else "—" for c in ("44","60"))
            lines.append(f"| {micro} | {mode} | {metric(arms['44'],'seconds')} | {metric(arms['60'],'seconds')} | {ratios} | {paired_memory('peak_process_gib')} | {paired_memory('min_free_gib')} |")
        winner=best(result["profiles"]);result["best_per_budget"]=winner
        lines+=[""]
        if winner["status"]=="MEASURED":
            selected=winner["selected_on_first_repeat"]
            lines.append(f"第一轮选出的最快配置分别为 44 GiB 的 `{selected['44']}` 和 60 GiB 的 `{selected['60']}`。在独立的第二轮，平均每步由 {winner['seconds_44']:.3f} 秒变为 {winner['seconds_60']:.3f} 秒，速度比 {winner['speed_ratio']:.3f}×，每步节省 {winner['seconds_saved_per_update']:+.3f} 秒。")
            formal=winner["fixed_formal_setting_vs_60"]
            if formal["status"]=="MEASURED":
                lines.extend(["",f"以固定配置（44 GiB、微批 4、full）为参照，第二轮测得的速度比为 {formal['speed_ratio']:.3f}×。"])
        else:
            lines.append(f"按预算选择配置后的第二轮验证状态为 `{winner['status']}`。")
        lines.append("")
    lines+=["相同配置的两轮速度比均使用 44 GiB 的秒数除以 60 GiB 的秒数。资源不足会记录原始错误，只有匹配样本、权重、设备和代码的成功试验参与比较。结论适用于这里测量的 R1216 解冻训练阶段。","",
            "[试验矩阵](plan.json) · [原始计时与误差](summary.json) · [队列状态](state.json)",""]
    study.write(capacity.OUT/"summary.json",summary)
    path=capacity.OUT/"REPORT.md";tmp=path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_text("\n".join(lines));tmp.replace(path)
    return summary


if __name__=="__main__":
    render()
