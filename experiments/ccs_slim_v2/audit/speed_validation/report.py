"""Summarize measured updates separately from projections and validation that still needs hardware."""
from datetime import datetime
from pathlib import Path
from statistics import mean, median

from study import EXP, FORMAL, MODELS, OUT, RUN, SIDES, arm_dir, now, read, write


def independent(run):
    x = read(run/"run.json")
    out = Path(x["output"])
    if x["status"] not in ("COMPLETE","COMPLETE_WITH_GAPS"):
        return None
    claims = {}
    for n in MODELS:
        first = read(out/n/"R1024/job.json")
        last = read(out/n/"R1216/job.json")
        own = out/n/"R1024/checkpoint_last.ckpt"
        ok = (first.get("previous") is None and Path(last["previous"])==own
              and first["model"]==last["model"]==n and first["options"]["weights"]==x["science"]["weights"]
              and str(own.relative_to(out)) in x["stages"][f"{n}/R1024/train"]["artifacts"])
        if not ok:
            raise ValueError(f"unexpected cross-model dependency for {n}")
        claims[n] = x["timings"][n]["wall_s"]
    shared = sum(t["wall_s"] for n,t in x["timings"].items() if n not in claims)
    serial = sum(claims.values()) + shared
    projected = max(claims.values()) + shared
    return dict(model_seconds=claims, common_seconds=shared, measured_serial_stages_s=serial,
                projected_two_gpu_stages_s=projected, projected_ratio=serial/projected,
                scope="stage durations; equal per-model speeds, separate cards; shared postprocessing serial")


def outcome(model, side, variant, repeat):
    d=arm_dir(model,side,variant,repeat)
    path=d/"outcome.json"
    if not path.exists():
        return None
    pointer=read(path)
    f=d/pointer["attempt"]/"result.json"
    if not f.is_file():
        raise ValueError(f"outcome missing result: {f}")
    return (read(f),f.parent)


def comparison(model,side,variant):
    pairs=[]
    statuses=[]
    for rep in (1,2):
        baseline=outcome(model,side,"full",rep)
        test=outcome(model,side,variant,rep)
        for arm in (baseline,test):
            statuses.append(arm[0]["status"] if arm else "PENDING")
        if not baseline or not test or baseline[0]["status"]!="PASS" or test[0]["status"]!="PASS":
            continue
        a,b=baseline[0],test[0]
        for key in ("checkpoint_sha","pair_order_sha","effective","precision","code","diagnostic_code","start","end"):
            if a[key]!=b[key]:
                raise ValueError(f"unmatched {model}/{side}/{variant}: {key}")
        if a["memory"]["uuid"] != b["memory"]["uuid"]:
            raise ValueError("device mismatch")
        pairs.append(dict(repeat=rep,full_s=mean(a["seconds"]),variant_s=mean(b["seconds"]),
                          ratio=mean(a["seconds"])/mean(b["seconds"]),
                          full_median_s=median(a["seconds"]),variant_median_s=median(b["seconds"]),
                          full_peak_gib=a["memory"]["peak_process_gib"],peak_gib=b["memory"]["peak_process_gib"],
                          max_loss_delta=max(abs(i-j) for i,j in zip(a["losses"],b["losses"])),
                          max_gradient_norm_delta=max(abs(i-j) for i,j in zip(a["gradient_norms"],b["gradient_norms"]))))
    if len(pairs)==2:
        x=outcome(model,side,"full",1)[0]
        y=outcome(model,side,"full",2)[0]
        if any(x[k]!=y[k] for k in ("pair_order_sha","checkpoint_sha","diagnostic_code")):
            raise ValueError("unmatched baseline repetitions")
        return dict(status="MEASURED",pairs=pairs,baseline_repeat_loss_delta=max(abs(i-j) for i,j in zip(x["losses"],y["losses"])),
                    baseline_repeat_gradient_norm_delta=max(abs(i-j) for i,j in zip(x["gradient_norms"],y["gradient_norms"])))
    return dict(status=next((s for s in statuses if s not in ("PASS","PENDING")),"PENDING"),pairs=pairs)


def sync_profile(model,side):
    arms=[outcome(model,side,"profile_"+n,1) for n in ("full","deferred")]
    if any(not a for a in arms):
        return dict(status="PENDING")
    if any(a[0]["status"]!="PASS" for a in arms):
        return dict(status="INCOMPLETE",reasons=[a[0].get("error") for a in arms])
    a,b=[arm[0] for arm in arms]
    if any(a[k]!=b[k] for k in ("pair_order_sha","checkpoint_sha","diagnostic_code")):
        raise ValueError("profiled samples or starting weights differ")
    summary={}
    for name,(_,directory) in zip(("full","deferred"),arms):
        prof=read(directory/"profile.json")
        summary[name]=dict(local_scalar_calls=prof["events"].get("aten::_local_scalar_dense",{}).get("count",0),
                           stream_wait_self_cpu_ms=sum(v["self_cpu_ms"] for k,v in prof["events"].items() if "streamsynchronize" in k.lower()),
                           named_scan_cuda_ms=prof["named_selective_scan_cuda_ms"], total_cuda_event_ms=prof["cuda_event_ms"],
                           trace=str((directory/"trace.json.gz").relative_to(OUT)))
    return dict(status="MEASURED",**summary)


def render():
    status=read(OUT/"state.json") if (OUT/"state.json").exists() else {}
    cpu=read(OUT/"cpu_validation.json") if (OUT/"cpu_validation.json").exists() else {}
    smoke=independent(EXP/"reports/smoke/20261201T104955Z_b2b955a3_probe_fix")
    medium=independent(FORMAL)
    data=dict(updated=now(),controller=status,cpu=cpu,parallel=dict(hardware="ONE_GPU; dual-device test unavailable",
              smoke_projection=smoke,medium_projection=medium),comparisons={},profiles={})
    lines=["# CCS-SLiM v2 加速验证","",f"运行状态为 `{status.get('status','PREPARING')}`。",
           f"正式训练记录在 `reports/medium/{RUN}`。",""]
    if cpu.get("status")=="PASS":
        lines+=["## 已完成的 CPU 对照","",
                "使用轻量 CPU 主干和真实匹配头，对每个模型执行两次 AdamW 更新。full、selective 和延后读取统计三种配置逐项核对了损失、日志值、参数梯度和更新后状态。两组独立进程分别按串行和并行运行，各模型对应的参数摘要一致。"]
        lines.append("")
        data["cpu_profile"] = {}
        data["cpu_activations"] = {}
        for x in cpu["serial"]:
            n=x["model"]
            path=OUT/"cpu_profile"/n/"result.json"
            phrase=""
            if path.is_file():
                sample=read(path)["cpu_profile_event_counts"]
                data["cpu_profile"][n]=sample
                before=sample["full"]["aten::_local_scalar_dense"]
                after=sample["deferred"]["aten::_local_scalar_dense"]
                phrase=f"在一个更新的 CPU Profiler 中，标量取值调用从 {before} 次降到 {after} 次。"
            observation=OUT/"cpu_recompute"/n/"result.json"
            if observation.is_file():
                evidence=read(observation)["cpu_activation_observations"]
                data["cpu_activations"][n]=evidence
                a,b=evidence["full"],evidence["selective"]
                af,bf=a["module_entries"]["backward"],b["module_entries"]["backward"]
                phrase+=(f"在单次更新的反向阶段，CCFI 进入次数从 {af['ccfi']} 降到 {bf['ccfi']}，"
                         f"细化模块从 {af['refinement']} 降到 {bf['refinement']}。首个微批前向中，"
                         f"按存储去重的中间激活从 {a['saved_activation_storage_bytes']/2**20:.2f} "
                         f"变为 {b['saved_activation_storage_bytes']/2**20:.2f} MiB（CPU 小尺寸夹具）。")
            lines.append(f"- {n} 的两次更新共延后读取 {x['deferred_scalar_counts']['deferred']} 个统计标量。{phrase}")
        lines+=["",f"两模型 CPU 进程的实际重叠时间为 {cpu['overlap_seconds']:.2f} 秒。GPU 速度需要另行实测。",""]
    lines+=["## 同卡实测","",
            "每个模型都从自己通过哈希校验的 Medium R1024 第 5000 步固定检查点开始。R1024 和 R1216 分别保持 BF16、微批 4、累积 4 次。每臂预热 3 步，计时 20 个解冻更新，成对按相同位置、行号和图像对校验顺序。两轮颠倒执行顺序。每步墙钟包含统计回传及检查点写盘。Profiler 在单独进程记录另外一个更新。","",
            "| 模型 | 尺寸 | 变体 | 状态 | full / 变体 秒每步（两轮均值） | 两次速度比 | 变体进程峰值 GiB |","|---|---:|---|---|---:|---|---:|"]
    for model in MODELS:
        for side in SIDES:
            for variant in ("selective","deferred"):
                c=comparison(model,side,variant);data["comparisons"][f"{model}/{side}/{variant}"]=c
                pairs=c["pairs"]
                if len(pairs)==2:
                    vals=f"{mean(x['full_s'] for x in pairs):.3f} / {mean(x['variant_s'] for x in pairs):.3f}"
                    ratios=" / ".join(f"{x['ratio']:.3f}" for x in pairs)
                    peak=f"{max(x['peak_gib'] for x in pairs):.2f}"
                else:vals=ratios=peak="—"
                lines.append(f"| {model} | {side} | {variant} | {c['status']} | {vals} | {ratios} | {peak} |")
            profile=sync_profile(model,side);data["profiles"][f"{model}/{side}"]=profile
    measured=[(k,c) for k,c in data["comparisons"].items() if c["status"]=="MEASURED"]
    if measured:
        lines+=["","两轮实测对照",""]
        for k,c in measured:
            ratios=[x["ratio"] for x in c["pairs"]]
            verdict="两轮均快于 full" if min(ratios)>1 else "两轮均慢于 full" if max(ratios)<1 else "两轮结果未显示一致的速度优势"
            loss=max(x["max_loss_delta"] for x in c["pairs"])
            grad=max(x["max_gradient_norm_delta"] for x in c["pairs"])
            lines.append(f"- {k} {verdict}。对应更新的最大损失偏差为 {loss:.4g}（full 两次重复 {c['baseline_repeat_loss_delta']:.4g}），最大梯度范数偏差为 {grad:.4g}（full 两次重复 {c['baseline_repeat_gradient_norm_delta']:.4g}）。")
    lines+=["","速度比采用同一轮 full 的平均秒数除以变体的平均秒数，大于 1 表示变体更快。逐轮损失、梯度范数偏差和 full 自身的重复误差在 summary.json 中。","",
            "## CPU 与 GPU 同步采样",""]
    for k,v in data["profiles"].items():
        if v["status"]=="MEASURED":
            a,b=v["full"],v["deferred"]
            lines.append(f"- {k} 的标量读取次数由 {a['local_scalar_calls']} 变为 {b['local_scalar_calls']}，流同步的 CPU 自耗时由 {a['stream_wait_self_cpu_ms']:.2f} 变为 {b['stream_wait_self_cpu_ms']:.2f} ms。两份 Chrome trace 可定位调用。")
        else:lines.append(f"- {k} 为 {v['status']}。")
    lines+=["","## 两模型分卡并行","",
            "本机只有一张 PRO 5000。下列时间按两模型独占两张同速卡、各自速度与实测相同、共同复算在末尾串行的假设计算。双卡实际耗时仍待第二台设备验证。",""]
    for name,calc in (("Smoke",smoke),("Medium",medium)):
        if calc:
            lines.append(f"- {name} 实测阶段用时合计 {calc['measured_serial_stages_s']/60:.2f} 分钟，双卡排程投影为 {calc['projected_two_gpu_stages_s']/60:.2f} 分钟，相当于 {calc['projected_ratio']:.2f} 倍。已核对各模型独立初始化和跨分辨率检查点路径。")
    if (OUT/"noninterference.json").is_file():
        lines+=["","[正式训练与进程核对](noninterference.json) · [排队保护测试](control_tests.log) · [计时路径预检](measurement_preflight.log)"]
    lines+=["","[结构化结果](summary.json) · [CPU 回执](cpu_validation.json) · [后台任务状态](state.json)",""]
    write(OUT/"summary.json",data)
    path=OUT/"REPORT.md";tmp=path.with_suffix(".tmp");tmp.write_text("\n".join(lines));tmp.replace(path)


if __name__=="__main__":
    render()
