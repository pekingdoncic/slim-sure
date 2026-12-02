"""Rebuild a run's tables, provenance, paired comparisons and scientific gate from disk."""
import argparse
import csv
import json
from pathlib import Path

from ..common import BUDGET, DEV, EXP, OLD, atomic_path, digest, maybe, read, sha, write
from ..evaluation.conversion import conversion
from .evidence import LABELS, expected, historical, read_model
from .gates import bootstrap, comparable, diff, evaluate

FIELDS=("model origin run_id budget committed_exposures visits visited_rows unique_pairs seeds resolution rru "
        "md_split md_pairs tp_split tp_pairs eval_precision train_precision md_aggregation tp_aggregation "
        "md_auc5 md_auc10 md_auc20 tp_auc5 tp_auc10 tp_auc20 lt_pct other_pct pool_pct halo_pct gt_rank "
        "gt_rank_den margin margin_den lt_fixed_den lt_precision_pct lt_child_den lt_epe_px delta_abs_sum "
        "delta_count delta_saturated delta_abs_mean delta_saturation_ratio params median_ms p95_ms "
        "speed_resolution speed_rru infer_allocated_gib infer_reserved_gib micro_R1024 micro_R1216 "
        "train_R1024_pairs_s train_R1216_pairs_s train_R1024_s_step train_R1216_s_step training_compute_s "
        "training_stage_wall_s train_plus_eval_wall_s training_peak_reserved_gib initial_sha checkpoint_sha "
        "manifest_sha texture_sha missing_reason").split()


def csvfile(path,rows,fields=()):
    columns=list(dict.fromkeys([*fields,*(k for row in rows for k in row)]))
    with atomic_path(path) as tmp,tmp.open("w",newline="",encoding="utf-8") as fp:
        writer=csv.DictWriter(fp,fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:"N/A" if row.get(k) is None else row[k] for k in columns})


def fmt(n):
    if n is None:
        return "N/A"
    if isinstance(n,float):
        return f"{n:.4f}"
    return str(n)


def markdown(path,lines):
    with atomic_path(path) as tmp:
        tmp.write_text("\n".join(lines)+"\n",encoding="utf-8")


def table(rows,cols):
    return ["| "+" | ".join(cols)+" |","|"+"---|"*len(cols),
            *["| "+" | ".join(fmt(r.get(c)).replace("|","／") for c in cols)+" |" for r in rows]]


def collect(report,state,wanted):
    spec=state["science"]
    baseline=Path(spec["baseline_report"])
    data=historical(baseline,wanted,spec.get("solver_sha"))
    timings=state.get("timings",{})
    inherited={label:value[0] for label,value in data.items()}
    for name in state["models"]:
        label=LABELS[name]
        root=Path(state["output"])/name
        selected=root/"R1216/checkpoint_best.ckpt" if name!="p0" else Path(spec["weights"])
        frozen=maybe(report/"selection.json").get(name,{})
        signature=sha(selected) if selected.is_file() else None
        meta=dict(origin="rerun",run_id=state["run_id"],wall_scope="v2 timed model stages incl. probes and both resolution benchmarks",budget=sum(BUDGET[state["mode"]])*16 if name!="p0" else 0,
                  rru=spec["configs"][name]["refine_iters"],initial_sha=spec.get("weights_sha"),
                  checkpoint_sha=signature,checkpoint_verified=bool(signature and signature==frozen.get("sha256")),
                  manifest_sha=spec.get("manifest_sha"),solver_sha=spec.get("solver_sha"),
                  seeds="66/166/266/366",texture_sha=spec.get("texture_sha"),eval_precision="float16",
                  training_stage_wall_s=timings.get(name,{}).get("train_s"),
                  train_plus_eval_wall_s=timings.get(name,{}).get("wall_s"))
        # Use the historical domain's explicit development aggregation.
        for domain in ("md","tp"):
            meta[domain+"_aggregation"]=inherited.get("P3_v1",{}).get(domain+"_aggregation","scene_equal")
        data[label]=read_model(label,root,meta,wanted)
        if state.get("status")=="PENDING_ON_SERVER":
            data[label][0].update(origin="PENDING_ON_SERVER",planned_budget=meta["budget"],budget=None)
            data[label][0]["missing_reason"]="未运行服务器 Probe、训练、开发评估与测速"
    for label in ("P3_v2","P4_v2"):
        data.setdefault(label,(dict(model=label,origin="not_run",missing_reason="model not run"),{},{},{}))
    return data


def summarize(report):
    state=read(report/"run.json")
    wanted=expected()
    data=collect(report,state,wanted)
    rows={k:v[0] for k,v in data.items()}
    scenes={k:v[1] for k,v in data.items()}
    raw={k:v[2] for k,v in data.items()}
    sources={k:v[3] for k,v in data.items()}
    write(report/"development_sources.json",dict(sources=sources,pair_files=raw,per_scene=scenes,
                                                 coverage={k:[v.get("md_pairs",0),v.get("tp_pairs",0)] for k,v in rows.items()}))
    csvfile(report/"final_comparison.csv",list(rows.values()),FIELDS)
    compact=("model origin budget resolution rru md_pairs tp_pairs md_auc10 tp_auc10 lt_pct other_pct "
             "pool_pct halo_pct median_ms infer_reserved_gib").split()
    main=["# R1216 开发比较","",
          "AUC 使用百分制，LT、Other、入池和 halo 为百分数。N/A 的原因见证据列。P0 无训练预算，TP 无稠密点 GT，非 LHG 模型的残差不适用。","",
          *table(list(rows.values()),compact)]
    for title,cols in (("域与口径","md_split md_aggregation md_auc5 md_auc10 md_auc20 tp_split tp_aggregation tp_auc5 tp_auc10 tp_auc20"),
                       ("固定分母与精度","lt_fixed_den lt_pct other_pct lt_pooled_pct other_pooled_pct pool_pct halo_pct gt_rank gt_rank_den margin margin_den lt_precision_pct lt_child_den lt_epe_px"),
                       ("图残差与推理成本","delta_abs_sum delta_count delta_abs_mean delta_saturated delta_saturation_ratio delta_sat_pct params speed_resolution speed_rru median_ms p95_ms infer_allocated_gib infer_reserved_gib"),
                       ("预算与训练成本","budget visits visited_rows unique_pairs seeds train_precision eval_precision micro_R1024 micro_R1216 train_R1024_pairs_s train_R1216_pairs_s train_R1024_s_step train_R1216_s_step training_compute_s training_stage_wall_s train_plus_eval_wall_s training_peak_allocated_gib training_peak_reserved_gib training_peak_process_gib"),
                       ("可追溯性","checkpoint_sha initial_sha manifest_sha texture_sha missing_reason")):
        main+=["","## "+title,"",*table(list(rows.values()),["model",*cols.split()])]
    markdown(report/"final_comparison.md",main)
    diffs=[]; cis={}
    metrics=dict(lt_pct="md",other_pct="md",pool_pct="md",halo_pct="md",gt_rank="md",margin="md",
                 lt_epe_px="md",lt_precision_pct="md",md_auc5="md",md_auc10="md",md_auc20="md",
                 tp_auc5="tp",tp_auc10="tp",tp_auc20="tp",median_ms="speed",p95_ms="speed",
                 infer_reserved_gib="speed",infer_allocated_gib="speed")
    comparisons=[(n,o) for n in ("P3_v2","P4_v2") for o in ("P1","P2","P3_v1","P4_v1")]
    comparisons.append(("P4_v2","P3_v2"))
    if "p3_route_ctrl" in rows:
        comparisons.append(("P3_v2","p3_route_ctrl"))
    scientific_scenes={s for s,_ in wanted["md"]}
    for n,o in comparisons:
        a,b=rows[n],rows[o]
        label=n+" - "+o
        rec=dict(comparison=label,new_budget=a.get("budget"),old_budget=b.get("budget"),
                 new_speed_R=a.get("speed_resolution"),old_speed_R=b.get("speed_resolution"),
                 new_RRU=a.get("speed_rru"),old_RRU=b.get("speed_rru"))
        rec.update({k:diff(a,b,k,domain) for k,domain in metrics.items()})
        rec["comparable_md"]=bool(comparable(a,b,"md"))
        rec["comparable_tp"]=bool(comparable(a,b,"tp"))
        rec["comparable_speed"]=bool(comparable(a,b,"speed"))
        if a.get("budget") and b.get("budget") and a["budget"]!=b["budget"]:
            rec["scope"]="cross-budget descriptive only"
            for k in ("lt_pct","md_auc10","tp_auc10","median_ms"):
                if a.get(k) is not None and b.get(k) is not None:
                    rec["descriptive_"+k]=a[k]-b[k]
        if comparable(a,b,"md"):
            sc=lambda key:{s:(None if z.get("lt_recall") is None else z["lt_recall"]*100)
                           for s,z in scenes[key]["md"].items()}
            cis[label]=bootstrap(sc(n),sc(o),scientific_scenes)
            rec.update({k:v for k,v in cis[label].items() if k in ("point_pp","lower_pp","upper_pp")})
        diffs.append(rec)
    # Same-budget timing deltas are descriptive; the device is shared and throughput is load-dependent.
    for rec,(n,o) in zip(diffs,comparisons):
        a,b=rows[n],rows[o]
        for field in ("training_compute_s","training_stage_wall_s","train_plus_eval_wall_s"):
            rec[field]=(a[field]-b[field] if a.get("budget_verified") and b.get("budget_verified")
                        and a.get("budget")==b.get("budget") and (field=="training_compute_s" or a.get("wall_scope")==b.get("wall_scope")) and a.get(field) is not None and b.get(field) is not None else None)
    csvfile(report/"differences.csv",diffs)
    write(report/"scene_bootstrap.json",cis)
    gate=evaluate(rows,cis.get("P4_v2 - P3_v2",{}))
    ledger=[]
    new=raw.get("P3_v2",{}).get("md")
    root=Path(state["output"])/"historical_replay"
    for label,a,b in (("P3_v1 same weights K8 -> K16",root/"K8/megadepth_pairs.jsonl",root/"K16/megadepth_pairs.jsonl"),
                      ("P3_v1 -> P3_v2",root/"K8/megadepth_pairs.jsonl",Path(new) if new else None)):
        ledger_rows=conversion(label,a,b,wanted["md"])
        only_k="same weights" in label
        cfg=state["science"]["configs"].get("p3_v2",{})
        for item in ledger_rows:
            item.update(resolution=1216,old_K=8,new_K=16 if only_k else cfg.get("router_topk"),
                        old_RRU=4,new_RRU=4 if only_k else cfg.get("refine_iters"),
                        old_checkpoint_sha=rows["P3_v1"].get("checkpoint_sha"),
                        new_checkpoint_sha=rows["P3_v1" if only_k else "P3_v2"].get("checkpoint_sha"))
        ledger.extend(ledger_rows)
    csvfile(report/"route_conversion.csv",ledger)
    gate["run_id"]=state["run_id"]
    gate["protocol"]=state["science"].get("protocol")
    write(report/"gate_receipt.json",gate)
    scientific=["# CCS-SLiM v2 开发研究报告","",state.get("scope","本报告记录流水线的实测覆盖。"),"",f"运行 {state['run_id']}，模式 {state['mode']}，流水线状态 {state.get('status')}。",
                "历史读取来源为 "+str(state["science"]["baseline_report"])+"。各项权重、清单、样本覆盖及场景结果见 development_sources.json 与主表。",
                "位姿 AUC 采用 0–100，归一化 AUC 乘 100。逐对失败保留在 AUC 分母。LT、Other 以每对固定源格 Recall 先场景内平均，再场景等权。",
                "Texture-Poor 没有可靠稠密点 GT，逐场景位姿与 32 px 空间覆盖见 development_sources.json。","",
                *table(list(rows.values()),compact),"","## 配对差值","",
                *table(diffs,"comparison lt_pct lower_pp upper_pp other_pct md_auc10 tp_auc10 median_ms new_speed_R old_speed_R new_RRU old_RRU".split()),
                "","区间为单种子下 8 个开发场景的配对 bootstrap。P3_v2 相对旧 P3 同时更改 K、路由权重和 RRU。路由权重的独立效应仅由同轮 p3_route_ctrl 对照估计。",
                "","## 源格转换","",*table([r for r in ledger if r["level"]=="pooled"],
                     "comparison band pairs expected den added added_rank1 added_strict added_success rescued lost net scene_equal_pp".split()),
                "","每个救回源格在旧组均未成功；邻格对应的已有成功子点计入旧组。两端 NPZ 的 source、target 和 flags 可复核逐格结果。",
                "","## 工程门禁","",f"P3 独立判定 {gate['p3']['status']}，P4 新增价值 {gate['p4']['status']}，资源 {gate['resources']['status']}，整体 {gate['overall']}。"]
    by_label={r["comparison"]:r for r in diffs}
    for label in ("P3_v2 - P3_v1","P4_v2 - P3_v2","P4_v2 - P4_v1","P3_v2 - p3_route_ctrl"):
        if label not in by_label:
            continue
        d=by_label[label]
        scientific+=["",label,
                     f"低纹理 Recall 变化 {fmt(d['lt_pct'])} pp，95% 场景区间 [{fmt(d.get('lower_pp'))}, {fmt(d.get('upper_pp'))}] pp。"
                     f"正确边入池率变化 {fmt(d['pool_pct'])} pp，Other Recall 变化 {fmt(d['other_pct'])} pp。"
                     f"MD / TP AUC@10 分别变化 {fmt(d['md_auc10'])} / {fmt(d['tp_auc10'])} pp。",
                     f"中位 matcher 延迟变化 {fmt(d['median_ms'])} ms，推理峰值 reserved 变化 {fmt(d['infer_reserved_gib'])} GiB。"
                     f"同预算训练计算时间变化 {fmt(d['training_compute_s'])} 秒，含评估与 Probe 的模型任务时间变化 {fmt(d['train_plus_eval_wall_s'])} 秒。"]
    scientific+=["","全部时间差均为本轮与对应参照的实测差。共享设备负载、训练实际 microbatch 和 RRU 次数应与差值一同解读。"
                 "N/A 表示当前资料不足以判断加速、延迟抵消或收益保留。"]
    for group in ("p3","p4","resources","exploratory"):
        rules=gate[group] if group=="exploratory" else gate[group]["criteria"]
        scientific+=["",group,"",*table([dict(item=k,**v) for k,v in rules.items()],("item","value","operator","limit","status"))]
    scientific+=["","历史公共基准暴露与本轮执行分开记录。本轮正式域执行见 sealed_status.json。",
                 "下一步按门禁回执补齐缺失的开发证据或复验未达项。" if gate["overall"]!="GO" else
                 "本轮满足预登记条件，可在冻结身份下显式授权正式评测。"]
    markdown(report/"FINAL_RESEARCH_REPORT.md",scientific)
    negatives=["# 负结果与证据缺口","",f"运行状态 {state.get('status')}，错误或暂停原因 {state.get('error') or '无记录'}。"]
    for r in diffs:
        missing=[k for k in ("lt_pct","md_auc10","tp_auc10","median_ms") if r[k] is None]
        adverse=[f"{k} {r[k]:.4f}" for k in metrics if r[k] is not None and
                 (r[k]>0 if k in ("gt_rank","lt_epe_px","median_ms","p95_ms","infer_reserved_gib","infer_allocated_gib") else r[k]<0)]
        ci=cis.get(r["comparison"],{})
        if ci and ci["lower_pp"]<=0<=ci["upper_pp"]:
            adverse.append("LT 区间含零")
        if missing: adverse.append("缺少可比值 "+", ".join(missing))
        if r.get("scope"): adverse.append(r["scope"])
        negatives.append(r["comparison"]+"："+("；".join(adverse) or "所列指标未观察到退化"))
    missing=state.get("missing",{})
    for key,reason in missing.items():
        negatives.append(str(key)+"："+str(reason))
    if not state.get("models"):
        negatives.append("本轮没有已安排的训练模型。")
    for label,row in rows.items():
        if row.get("origin")=="not_run":
            negatives.append(label+" 未执行。")
    negatives.extend(k+"："+v["missing_reason"] for k,v in rows.items() if v.get("missing_reason"))
    negatives.extend(f"{r['comparison']}：{r['reason']}" for r in ledger if r["level"]=="pooled" and r.get("reason"))
    negatives+=["","边超限记录："+str(report/"edge_budget_events.jsonl") if (report/"edge_budget_events.jsonl").exists() else "本轮无记录的边预算超限。"]
    negatives.append("正式域状态："+json.dumps(maybe(report/"sealed_status.json"),ensure_ascii=False))
    markdown(report/"NEGATIVE_RESULTS.md",negatives)
    return gate


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    args=p.parse_args()
    from ..common import lock
    with lock(args.run_dir/"run.lock",blocking=False):
        summarize(args.run_dir)
