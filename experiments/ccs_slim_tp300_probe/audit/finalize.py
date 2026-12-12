"""Write the measured comparisons and verify the final on-disk publication."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tpreport import *
from verify_run import verify
from cpu_timing import timing
from inputs import validate
from lineage import lineage

def audit_external(out,ext):
    roots=[ROOT/"external",ROOT/"third_party",ROOT/"baselines",ROOT/"experiments/phase_b",ROOT/"external/phase_b",ROOT.parent,ROOT.parent/"git_repos",Path.home()/"projects",Path.home()/".cache/torch/hub",Path.home()/".cache/torch/hub/checkpoints",Path.home()/".cache/huggingface/hub",Path.home()/"miniconda3/envs"]
    data=[]
    for m,x in ext.items():
        tags=(m.lower(),"romatch" if m=="RoMa" else "loma")
        for p in roots:
            found=sorted(child.name for child in p.iterdir() if any(t in child.name.lower() for t in tags)) if p.is_dir() else []
            data.append(dict(model=m,location=str(p),directory_exists=p.is_dir(),matching_entries="|".join(found),selected_repo=x["repo"],selected_weight=x["weights"],interpreter=x["python"],adapter=x["adapter_entry"]))
    csvout(out/"external_discovery.csv",data)

def finalize(out,rerender=True):
    identity=read(out/"identity.json");rows=cohort(identity["mode"])
    state=read(out/"run_status.json");check(state["phase"]=="COMPLETE","finalize only complete runs")
    selected=state["selected"];ext=read(out/"external_status.json");audit_external(out,ext)
    models=[*MODELS,"S832",*[m for m,x in ext.items() if x["status"]=="COMPLETE"],"FUSE"]
    if rerender:
        _,counts=report(out,rows,models,ext,"ABC",selected)
        state.update(counts);dump(out/"run_status.json",state)
    board=csvin(out/"leaderboard.csv");scene=csvin(out/"scene_metrics.csv");deltas=csvin(out/"paired_deltas.csv")
    dic={(x["model"],x["method"]):float(x["auc10"]) for x in board}
    rank=sorted(((v,m) for (m,k),v in dic.items() if k=="U5" and m!="oracle_select_A_B"),reverse=True)
    scs={(x["model"],x["method"],x["scene"]):float(x["auc10"]) for x in scene}
    ci={(x["left"],x["right"]):x for x in deltas}
    def describe(a,b):
        d=ci[a,b]
        return f"{float(d['delta']):+.3f} 分，场景内配对 95% 区间 [{float(d['ci_low']):+.3f}, {float(d['ci_high']):+.3f}]（{d['interpretation']}）"
    text=f"## 实验解读\n\n在预先指定的 U5 口径下，F8 相对同 K 的冻结 P8 为 {describe('F8/U5','P8/U5')}。P8 相对 P16 为 {describe('P8/U5','P16/U5')}。相同 K=6 时，将 coarse 阈值从 0.1 提到 0.2 的变化为 {describe('P6/U5','P6_01/U5')}。\n\n"
    text+=f"融合相对 A（{selected}）为 {describe('FUSE/U5',selected+'/U5')}，相对 S832 为 {describe('FUSE/U5','S832/U5')}。事后 oracle U5 为 {dic['oracle_select_A_B','U5']:.3f} 分。\n\n"
    text+=f"按 U5 排名第一的 {rank[0][1]}，在三个场景的 AUC@10 分别为 "+ "、".join(f"{s} 为 {scs[rank[0][1],'U5',s]:.3f}" for s in SCENES)+"。三个场景在主指标中各占三分之一。\n\n"
    text+="### 提高 MAGSAC 迭代上限的效果\n\n五次随机排列在两种上限间逐对相同。OpenCV 可以提前终止，实际迭代次数未导出。下表同时给出逐场景 10k−1k 差值。\n\n"
    col=["模型","排序","1k AUC@10","10k AUC@10","总体变化","95%下界","95%上界",*SCENES];items=[]
    for m in (selected,"S832","FUSE",*[m for m,x in ext.items() if x["status"]=="COMPLETE"]):
        for sfx,ordering in (("_5","五次排列"),("_space","空间单次")):
            hi="M10k"+sfx;lo="M1k"+sfx
            x=ci[m+"/"+hi,m+"/"+lo]
            items.append([m,ordering,dic[m,lo],dic[m,hi],float(x["delta"]),float(x["ci_low"]),float(x["ci_high"]),*[scs[m,hi,s]-scs[m,lo,s] for s in SCENES]])
    text+=mdtable(col,items)+"\n\n"
    norm=csvin(out/"S832_norm.csv")
    before=np.asarray([json.loads(x["count_valid"]) for x in norm]);after=np.asarray([json.loads(x["count_after_cut"]) for x in norm])
    fallback=np.asarray([json.loads(x["count_after_fallback"]) for x in norm])
    text+=f"### S832 的前向口径\n\n官方权重 R832，RRU-4，coarse 匹配阈值 0.1。两端有效粗网格合计 {int(before.sum()):,} 个，特征范数阈值 0.30 后保留 {int(after.sum()):,} 个（{100*after.sum()/before.sum():.3f}%），原生回退改变了 {int((after!=fallback).any(axis=1).sum())} 对的候选数。三个场景重复前向均已核验坐标和分数。S832 耗时测量含置信度提取、坐标回映和同步，历史分支沿用其原测速口径。\n\n"
    text+="### 原始实验数据读取\n\npair_results.csv 每行记录模型、场景、原生 pair ID、排列、状态与双角。archive_npz 指向 raw 下的压缩文件。p、q 是原图坐标，native_index 是原生行号，wh 采用宽、高。每次求解的 mask_prefix 对应同名 _indices、_estimate_mask 与 _recover_mask。掩码采用 numpy.packbits；以 numpy.unpackbits(mask)[:n] 解码后按 _indices 对齐。缺失掩码由逐对表中的空内点数标识。FUSE 的 source_branch 以 0/1 表示 A/B，a_to_fused、b_to_fused 指向保留的融合行，a_kept、b_kept 标记原点是否直接保留。未进行模型间置信度比较。几何表的覆盖率以占用网格总数除以可用网格总数。oracle 的记录引用实际选中分支的 NPZ。\n\n"
    if len(rows)==9:text+="本次仅 9 对，排名用于检查整条链路。完整 300 对按独立 run 发布。\n\n"
    lines=lineage(out)
    text+="### 权重与实际前向配置\n\n"+mdtable(["模型","K","coarse阈值","Norm系数","分辨率","RRU","checkpoint步","训练样本曝光"],[[x.get(k) for k in ("model","K","coarse_thr","norm_fraction","side","RRU","selected_step","exposures")] for x in lines])+"\n\n五组阶段 A 的历史评测身份均由原流水线的配置、权重关联和摘要规则独立重建。各分支的权重与前向身份 SHA-256、真实加载入口见 model_lineage.csv。S832 官方权重记录 116546 步，epoch 索引 18，样本曝光量未记录。\n\n"
    unique=validate(out,rows,identity["protocol_sha256"])
    records=csvin(out/"pair_results.csv")
    times,median,p95=timing(out,rows,selected,records)
    fail=defaultdict(lambda:dict(trials=0,insufficient_matches=0,geometric_failure=0,ok_over10=0,ok_within10=0))
    for row in records:
        if row["model"]=="oracle_select_A_B":continue
        counter=fail[row["model"],row["scene"],row["method"]]
        counter["trials"]+=1
        if row["status"]!="ok":
            counter["insufficient_matches" if row["status"]=="insufficient_matches" else "geometric_failure"]+=1
        else:
            counter["ok_within10" if float(row["pose_deg"])<=10 else "ok_over10"]+=1
    failrows=[dict(model=m,scene=s,method=method,**v) for (m,s,method),v in fail.items()]
    csvout(out/"solver_failures.csv",failrows)
    negpath=out/"negative_results.md"
    add="\n## 逐场景 U5 失败分解\n\n单位为图像对×排列。几何失败和不足 5 点均计入 AUC 分母。全部方法见 solver_failures.csv。\n\n"
    add+=mdtable(["模型","场景","总数","不足5点","几何求解失败","返回位姿且超10度","双角≤10度"],[[x[k] for k in ("model","scene","trials","insufficient_matches","geometric_failure","ok_over10","ok_within10")] for x in failrows if x["method"]=="U5"])+"\n"
    note(negpath,negpath.read_text()+add)
    text+=f"### 耗时与图像身份\n\n在单 CPU 进程中用现有原图匹配重建 FUSE，排除文件读取与位姿求解，融合中位 {median:.2f} ms、P95 {p95:.2f} ms；逐对原图坐标、来源顺序和抑制映射完全复现。融合阶段未分配 GPU。每个配置、每种方法的排序和求解时间见 cpu_solver_timing.csv。{unique} 张不同 TP 原图的字节哈希均通过 v3 与 v2_diag 两套归档核验，见 TP_input_hashes.csv。\n\n"
    text+=mdtable(["模型","方法","CPU排序中位 ms","CPU求解中位 ms","CPU求解 P95 ms"],[[x["model"],x["method"],x["sort_median_ms"],x["solve_median_ms"],x["solve_p95_ms"]] for x in times if x["model"] in (selected,"S832","FUSE") and x["method"] in ("U5","M1k_5","M10k_5")])+"\n\n"
    p=out/"FINAL_TP_REPORT.md"
    content=p.read_text();idx=content.index("## 统一求解");note(p,content[:idx]+text+content[idx:])
    def htable(cols,rs):
        return "<section><table><thead><tr>"+"".join("<th>"+html.escape(str(c))+"</th>" for c in cols)+"</tr></thead><tbody>"+"".join("<tr>"+"".join("<td>"+html.escape(f"{v:.4f}" if isinstance(v,float) else str(v))+"</td>" for v in vals)+"</tr>" for vals in rs)+"</tbody></table></section>"
    report_html=out/"FINAL_TP_REPORT.html";body=report_html.read_text()
    extra="<h2>逐场景 U5</h2>"+htable(["模型",*SCENES],[[m,*[scs[m,"U5",s] for s in SCENES]] for _,m in rank])
    extra+="<h2>MAGSAC 迭代上限</h2>"+htable(col,items)
    extra+="<h2>预先指定的配对比较</h2>"+htable(["左","右","差值","95%下界","95%上界","判断"],[[r["left"],r["right"],float(r["delta"]),float(r["ci_low"]),float(r["ci_high"]),r["interpretation"]] for r in deltas])
    note(report_html,body.replace("<h2>逐对求解记录</h2>",extra+"<h2>逐对求解记录</h2>"))
    verify(out)
    print(out/"FINAL_TP_REPORT.md",flush=True)

if __name__=="__main__":
    runcheck();finalize(Path(sys.argv[1]).resolve())
