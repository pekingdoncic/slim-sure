"""CPU-only publication pass. Regenerate comparisons and four report tables from completed receipts."""
import argparse
from collections import defaultdict
from pathlib import Path
from experiments.ccs_slim_v2_diag.diag.protocol import HERE,DOMAINS,V1,V2,csvfile,digest,read,write,pair_key,atomic,root_path
from experiments.ccs_slim_v2_diag.diag.metrics import aggregate
from experiments.ccs_slim_v2_diag.diag.report import delta,render
from experiments.ccs_slim_v2_diag.diag.sweep_k_thr import eligible


FIELDS=("md_auc10","tp_auc10","tp_1012_auc10","tp_1026_auc10","tp_1029_auc10","tp_epi_consist","median_ms")


def rebuild(d):
    d=d.resolve()
    if (HERE/"reports").resolve() not in d.parents:
        raise ValueError("not a diagnostics run")
    state=read(d/"status.json")
    if state["stage"]!="finished":raise ValueError("wait for finished run before rebuilding")
    results=read(d/"results.json");rows=results.get("sweep_k_thr",[])
    # Keep the runnable selection frontier and also publish all comparable measured counterfactuals.
    measured=[r for r in rows if r.get("complete") and r.get("comparable") and r.get("median_ms") is not None and not r.get("oracle")]
    def dominates(a,b):
        differences=(a["tp_auc10"]-b["tp_auc10"],a["md_auc10"]-b["md_auc10"],b["median_ms"]-a["median_ms"])
        return min(differences)>=0 and max(differences)>0
    front={r["key"] for r in measured if not any(dominates(other,r) for other in measured)}
    for r in rows:
        r["pareto_all_comparable"]=r["key"] in front
        r["pareto_deployable"]=r.get("pareto",False)
    selection=results.get("selection",{})
    default=next((r for r in rows if r["k"]==16 and r["top_n"] is None and r["residual"]==1 and "A" in r.get("stages",())),None)
    resolution=results.get("historical_reproduction")
    hist=dict(results.get("history",{}).get("P3_v1",{}))
    # Use per-scene historical AUC when available. The original reported epi metric uses a different unit.
    root=root_path(HERE)
    v1=root/"experiments/lowtex_pro5000_hr_aug/outputs/medium"
    legacy=v1/"P3"/V1/"R1216/selected/texturepoor.json"
    if legacy.is_file():
        hist.update({f"tp_{scene}_auc10":q.get("auc@10") for scene,q in read(legacy).get("per_scene",{}).items()})
    p2=results.get("history",{}).get("P2",{})
    current_p2={}
    expected=[pair_key(r) for r in read(d/"cohort.json")["md"]]
    for folder in (d/"pairs/P2").glob("*/md"):
        sample=[read(f)["payload"]["row"] for f in folder.glob("*.json") if not f.name.endswith(".error.json")]
        m,_=aggregate(sample,expected,"md")
        if m["complete"]:current_p2=m
    references=[("current_P4_default",default or {},"matched current cohort")]
    if state["mode"]=="full":
        tag="imported; historical default reproduced" if resolution=="REPRODUCED" else "imported; arithmetic across runs; not a paired gain"
        references.extend([("imported_P3_v1",hist,tag),("imported_P2_MD",{"md_auc10":p2.get("md_auc10")},tag)])
        if results.get("current_p3_v1",{}).get("complete"):
            references.append(("current_P3_v1",results["current_p3_v1"],"selected historical checkpoint, same-machine rerun"))
        if current_p2:references.append(("current_P2_MD",{"md_auc10":current_p2["md_auc10"]},"selected historical checkpoint, same-machine rerun"))
    comparisons=[]
    for role in ("accuracy","deployment"):
        active=next((r for r in rows if r["key"]==selection.get(role)),None)
        if not active:continue
        for label,ref,origin in references:
            values={k:delta(active.get(k),ref.get(k)) for k in FIELDS}
            comparisons.append(dict(selection=role,config=active["key"],reference=label,origin=origin,**values))
            if label=="imported_P3_v1":
                selection.setdefault("differences",{})[role+" 相对历史 P3_v1（跨运行算术差，历史复现 "+str(resolution)+"）"]=values
    results["reference_deltas"]=comparisons;results["current_p2_md"]=current_p2.get("md_auc10")
    write(d/"results.json",results)
    csvfile(d/"candidate_comparisons.csv",comparisons,["selection","config","reference","origin",*FIELDS])
    render(d)
    dest=d/"DIAGNOSIS_REPORT.md";text=dest.read_text()
    default_ms=default and default.get("median_ms")
    extra=["", "完整的三维前沿标记为 sweep_k_thr.csv 中的 pareto_all_comparable，原生可部署配置的前沿标记为 pareto_deployable。候选相对各参照的明细在 [candidate_comparisons.csv](candidate_comparisons.csv)。"]
    if state["mode"]=="full" and default and default_ms is not None:
        origin=results.get("history",{}).get("P4_v2",{})
        ms=delta(default_ms,origin.get("median_ms"))
        extra+=["",f"当前默认 P4 的 matcher 中位 {default_ms:.2f} ms，历史中位 {float(origin['median_ms']):.2f} ms，跨运行算术差 {ms:+.2f} ms。两次硬件负载与确定性设置分别记录；部署预算使用当前实测 P1。"]
    if current_p2:
        extra+=["",f"本机重新评估的冻结 P2 的 MD@10 为 {current_p2['md_auc10']:.3f}。"]
    atomic(dest,lambda f:f.write(text+"\n".join(extra)+"\n"))
    return comparisons


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("run",type=Path);args=p.parse_args()
    out=rebuild(args.run);print(f"{len(out)} validated/labelled candidate-reference rows")
