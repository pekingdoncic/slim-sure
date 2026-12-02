"""Rebuild the four-table report from on-disk development results."""
import argparse
from pathlib import Path
from .protocol import read,write,atomic,csvfile

OUTPUTS=("sweep_k_thr","latency_profile","fp_audit","dustbin_pose_oracle","external_baselines")


def fmt(v):
    if v is None:return "N/A"
    if isinstance(v,float):return f"{v:.3f}"
    return str(v).replace("|","/").replace("\n"," ")


def table(rows,columns):
    headers=[v for k,v in columns]
    return ["| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in columns)+"|",
            *["| "+" | ".join(fmt(r.get(k)) for k,_ in columns)+" |" for r in rows]]


def delta(a,b):
    return float(a)-float(b) if a not in ("",None) and b not in ("",None) else None


def render(directory):
    d=Path(directory)
    state=read(d/"status.json")
    inputs=read(d/"results.json") if (d/"results.json").is_file() else {}
    for name in OUTPUTS:
        default_headers={"sweep_k_thr":["model","k","thr","top_n","residual","tp_auc10","md_auc10","median_ms"],
                         "latency_profile":["model","stage","median_ms","p95_ms"],"fp_audit":["model","level","band","category","count"],
                         "dustbin_pose_oracle":["model","arm","seed","md_auc10"],"external_baselines":["method","status","completed","reason"]}
        csvfile(d/(name+".csv"),inputs.get(name,[]),default_headers[name])
    sweep=inputs.get("sweep_k_thr",[]);history=inputs.get("history",{})
    lines=["# CCS-SLiM R1216 开发集诊断","",f"运行 `{d.name}`，模式 `{state['mode']}`，状态 **{state['status']}**。",
           "",f"默认复现状态 {inputs.get('baseline','PENDING_ON_SERVER')}。权重、数据、依赖与求解器身份见 identity.json。逐对证据位于 pairs/，逐场景指标位于 scenes/。","",
           "## 1　低纹理精度、通用精度与延迟","",
           "AUC 范围 0–100，主指标按场景等权。MD 资格线为可比默认 P4 的 MD@10 减 0.5 分。Top-N 后的点数、极线一致性和覆盖率基于求解器输入，LT/Other、Halo 和 LT EPE 沿用截断前固定源格。",""]
    lines+=["当前原版与诊断入口逐对核对结果 "+str(inputs.get("baseline","待测"))+"，对历史默认运行的复现状态 "+str(inputs.get("historical_reproduction","待测"))+"。逐对数量、顺序和位姿差异保存在 baseline_reproduction.json。",""]
    lines+=table(sweep,[("key","配置"),("stages","阶段"),("tp_auc10","TP@10"),("md_auc10","MD@10"),("median_ms","matcher ms"),
                        ("tp_1012_auc10","1012"),("tp_1026_auc10","1026"),("tp_1029_auc10","1029"),("tp_epi_consist","Sampson 合格比例"),
                        ("tp_cov_32px","源侧覆盖"),("top_n_triggered","截断对数"),("pareto","前沿")])
    selection=inputs.get("selection",{})
    lines+=["",f"通用精度约束下入选 {selection.get('accuracy') or '无已验证候选'}。另加延迟约束后入选 {selection.get('deployment') or '无已验证候选'}。"
            f" 延迟上限 {fmt(selection.get('budget_ms'))} ms，P1 来源 {selection.get('budget_source','待测')}。",
            f"阶段 B 的 K 为 {selection.get('b_ks',[])}，第二个 K 的选择依据为 {selection.get('b_reason','待测')}。",
            f"选中的配置仅用于本开发集。3D 非支配标志、计时重复数、有效匹配分母与 pooled AUC 见 sweep_k_thr.csv。"]
    for label,vals in selection.get("differences",{}).items():
        lines+=["",f"{label}。"+ "，".join(f"{k} {fmt(v)}" for k,v in vals.items())+"。"]
    if state["mode"]=="full" and selection:
        lines+=["",selection.get("replacement","开发集尚未形成可部署替代结论。")]
    if history:
        lines+=["","历史对照从 v2_medium_01/final_comparison.csv 及相应 run 的开发结果导入。"+
                "；".join(f"{name} 的 MD@10 / TP@10 / matcher ms 为 "+ " / ".join(fmt(history[name].get(k)) for k in ("md_auc10","tp_auc10","median_ms")) for name in ("P4_v2","P3_v2","P3_v1","P2","P1") if name in history)+"。"]
    lines+=["","## 2　耗时归因及 LHG 配对消融","",
            "无插桩 matcher 在数据传输后开始，在本次前向同步后结束。CUDA Event 分段另跑，归入 other_postprocess 的空隙包含未单独归属的 CPU 提交等待。native_coarse 是粗匹配子项，累计占比只计七个互斥主阶段。",""]
    lines+=table(inputs.get("latency_profile",[]),[("label","配置"),("stage","阶段"),("median_ms","中位 ms"),("p95_ms","P95 ms"),
                ("mean_ms","均值 ms"),("share_pct","占比 %"),("delta_p1_ms","相对 P1 均差 ms"),("delta_p1_pct","增量 %"),
                ("delta_p3_ms","相对 P3 均差 ms"),("delta_p3_pct","增量 %")])
    for name,val in inputs.get("attribution",{}).items():lines+=["",f"{name}：{val}。"]
    for k,val in inputs.get("ablation",{}).items():
        lines+=["",f"K={k} 的原生残差相对同 checkpoint 残差置零，TP@10 变化 {fmt(val.get('tp_auc10'))} 分，MD@10 变化 {fmt(val.get('md_auc10'))} 分。"]
    lines+=["","置零对照仍执行 Top-M、图消息和稀疏归一化，延迟只能描述该消融的实际工作量。","",
            "## 3　不可见输出与等量删除","",
            "下表为最终匹配的逐模型删除结果。粗级与最终输出、LT/Other、四类可判定结果和未知原因、全部置信度四分位数见 fp_audit.csv。",""]
    lines+=table(inputs.get("dustbin_pose_oracle",[]),[("model","模型"),("arm","删除"),("seed","种子"),("removed","删点数"),
              ("md_auc5","MD@5"),("md_auc10","MD@10"),("md_auc20","MD@20"),("failures","失败对"),
              ("md_auc10_B_minus_A","B−A"),("md_auc10_B_minus_C","B−C 均值"),("md_auc10_C_min","C 最低"),("md_auc10_C_max","C 最高")])
    for r in inputs.get("fp_audit",[]):
        if r.get("level")=="fine" and r["band"]=="all" and r["category"]=="invisible":
            lines+=["",f"{r['model']} 明确不可见 {r['count']}/{r['all_den']}，占全部 {fmt(r['pct_all'])}%，占可判定输出 {fmt(r['pct_known'])}%。"]
    for r in inputs.get("dustbin_pose_oracle",[]):
        if r["arm"]=="B" and r.get("md_auc10_B_minus_A") is not None:
            a=r["md_auc10_B_minus_A"];c=r["md_auc10_B_minus_C"]
            best_random_delta = r["md_auc10"] - r["md_auc10_C_max"]
            if a > 0 and best_random_delta > 0:
                msg = "理想删除同时超过原始匹配和五次随机删除的最高分，支持后续验证可学习 Dustbin"
            else:
                msg = "按同时超过原始匹配和五次随机删除最高分的判据，本组数据不足以优先引入 Dustbin"
            lines += ["", (
                f"{r['model']} 的 B−A 为 {a:+.3f} 分，B 相对五次随机删除均值为 {c:+.3f} 分，"
                f"相对随机删除最高分为 {best_random_delta:+.3f} 分。{msg}。"
            )]
    lines+=["","GT 删除收益仅适用于这批 MD 数据上的理想删除。","",
            "## 4　外部模型在相同 Texture-Poor 对上的差距",""]
    lines+=table(inputs.get("external_baselines",[]),[("method","方法"),("status","状态"),("completed","已完成"),("expected","预期"),
             ("tp_auc10","TP@10"),("delta_default_tp10","相对默认 P4"),("delta_selected_tp10","相对入选 P4"),("tp_epi_consist","极线一致性"),("tp_cov_32px","源侧覆盖"),("median_ms","原生 matcher ms"),("reason","原因")])
    lines+=["","300 对仅在 full 模式用于可比排名。旧 Phase B 的 36 对单列为历史背景，本仓库没有可验证的同协议逐对记录。","",
            "Texture-Poor 14 test、MegaDepth-1500 和 ScanNet-1500 的状态均为 NOT_RUN。"]
    if state.get("errors"):
        lines+=["","## 缺项"]+["",*["- "+x+": "+str(y) for x,y in state["errors"].items()]]
    atomic(d/"DIAGNOSIS_REPORT.md",lambda f:f.write("\n".join(lines)+"\n"))
    index=d.parent/"DIAGNOSIS_REPORT.md"
    if not index.exists() or d.name>=max((x.parent.name for x in d.parent.glob("*/status.json")),default=d.name):
        atomic(index,lambda f:f.write(f"# 最新 {state['mode']} 诊断\n\n[{d.name}]({d.name}/DIAGNOSIS_REPORT.md) · {state['status']}\n"))


if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("directory",type=Path)
    render(a.parse_args().directory)
