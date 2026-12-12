"""Fixed-denominator reporting, paired uncertainty and a self-contained paginated ledger."""
import base64
from collections import defaultdict
import gzip
import html
from tpcompute import *

def cube(records,rows):
    groups=defaultdict(dict)
    for r in records:
        key=(r["model"],r["method"],int(r["perm"]))
        check(r["pair_id"] not in groups[key],"duplicate trial")
        groups[key][r["pair_id"]]=r["pose_deg"]
    arrays={}
    for (m,a,i),pairs in groups.items():
        check(len(pairs)==len(rows),"incomplete arm")
        for s in SCENES:
            arr=np.array([float(pairs[r["pair_id"]]) if pairs[r["pair_id"]] not in ("",None) else np.inf for r in rows if str(r["scene"])==s])
            arrays.setdefault((m,a),{}).setdefault(s,{})[i]=arr
    return {key:{s:np.array([reps[i] for i in range(len(reps))]) for s,reps in ss.items()} for key,ss in arrays.items()}

def stat(row,v,k):
    row[k]=float(np.mean(v));row[k+"_sd"]=float(np.std(v,ddof=1)) if len(v)>1 else 0.
    row[k+"_min"]=float(min(v));row[k+"_max"]=float(max(v))

def tables(arrays):
    board=[];scenes=[]
    for (m,method),ss in arrays.items():
        values=[]
        for s in SCENES:
            a=ss[s]
            check(a.shape[0]==(5 if method in FIVE else 1),"permutation coverage")
            u=np.array([[sc.native_auc(rep)[f"auc@{t}"] for t in (5,10,20)] for rep in a])
            row=dict(model=m,method=method,scene=s,n_pairs=a.shape[1],trials=a.shape[0])
            for i,t in enumerate((5,10,20)): stat(row,u[:,i],"auc"+str(t))
            scenes.append(row);values.append(u)
        macro=np.mean(values,axis=0)
        row=dict(model=m,method=method,n_pairs=sum(a.shape[1] for a in ss.values()),trials=len(macro))
        for i,t in enumerate((5,10,20)): stat(row,macro[:,i],"auc"+str(t))
        row["auc10_permutation_values"]=json.dumps(macro[:,1].tolist())
        board.append(row)
    board.sort(key=lambda r:(r["method"]!="U5",r["method"],r["model"]=="oracle_select_A_B",-r["auc10"]))
    return board,scenes

def auc_formula(a,t):
    yes=a<t
    size=a.shape[-1]
    return (np.where(yes,t-a,0.).sum(axis=-1)+np.where(yes,a,0.).max(axis=-1)/2)*100/(size*t)

def validate_csv(out,rows,board,scenes):
    independent=cube(csvin(out/"pair_results.csv"),rows)
    errors=[]
    for rr in [*board,*scenes]:
        ss=independent[rr["model"],rr["method"]]
        pick=[rr["scene"]] if "scene" in rr else SCENES
        for t in (5,10,20):
            vals=np.mean([auc_formula(ss[s],t) for s in pick],axis=0)
            o={};stat(o,vals,"auc"+str(t))
            errors.extend(abs(rr[k]-v) for k,v in o.items())
    mx=float(max(errors))
    dump(out/"auc_recalculation.json",dict(source="pair_results.csv",independent="thresholded sum plus half last retained error",cells=len(errors),max_abs_error=mx,tolerance=1e-7,pass_check=mx<=1e-7))
    check(mx<=1e-7,"independent CSV AUC")
    return mx

def intervals(arrays,board,selected):
    scores={(r["model"],r["method"]):r["auc10"] for r in board}
    k=next(iter(arrays.values()))
    gen=np.random.default_rng(66)
    draws={s:gen.integers(0,k[s].shape[1],(3000,k[s].shape[1])) for s in SCENES}
    cached={}
    def boots(key):
        if key not in cached:
            cached[key]=np.mean([np.mean([auc_formula(rep[draws[s]],10) for rep in arr],axis=0) for s,arr in arrays[key].items()],axis=0)
        return cached[key]
    pairs=[((a,"U5"),(b,"U5")) for a,b in (("F8","P8"),("P8","P16"),("P6","P16"),("F8","P16"),("P6","P6_01"))]
    for m in dict.fromkeys(key[0] for key in arrays if key[0]!="oracle_select_A_B"):
        pairs.extend(((m,a),(m,b)) for a,b in (("R5","R0"),("U0","R0"),("U5","R5"),("U5","R0"),("M10k_5","M1k_5"),("M10k_space","M1k_space"),("U_space","U0")))
    if selected:
        pairs.extend((("FUSE","U5"),(m,"U5")) for m in (selected,"S832"))
    result=[]
    for a,b in pairs:
        if a not in arrays or b not in arrays: continue
        lo,hi=np.percentile(boots(a)-boots(b),[2.5,97.5])
        result.append(dict(left="/".join(a),right="/".join(b),delta=scores[a]-scores[b],ci_low=lo,ci_high=hi,
                           interpretation="证据不足" if lo<=0<=hi else "区间不跨零",draws=3000,seed=66))
    return result

def complement(records,selected):
    idx={(x["model"],x["method"],x["perm"],x["pair_id"]):x for x in records if x["model"] in (selected,"S832") and x["method"] in ("R0","U5")}
    summary=defaultdict(lambda:dict(both_pass=0,a_only=0,b_only=0,both_fail=0,a_rescue_ids=[],b_rescue_ids=[]))
    details=[];oracle=[]
    for (m,method,i,pid),a in idx.items():
        if m!=selected: continue
        b=idx["S832",method,i,pid];s=a["scene"]
        av,bv=[float(x["pose_deg"]) if x["pose_deg"] is not None else np.inf for x in (a,b)]
        group=("both_pass" if bv<=10 else "a_only") if av<=10 else ("b_only" if bv<=10 else "both_fail")
        strong="A" if av<=10 and bv>45 else "B" if bv<=10 and av>45 else ""
        sm=summary[s,method,i];sm[group]+=1
        if strong: sm[strong.lower()+"_rescue_ids"].append(pid)
        details.append(dict(scene=s,method=method,perm=i,pair_id=pid,A=selected,B="S832",a_pose_deg=a["pose_deg"],b_pose_deg=b["pose_deg"],
                            a_status=a["status"],b_status=b["status"],group=group,extreme_winner=strong))
        winner=a if av<=bv else b
        cp={k:v for k,v in winner.items() if k not in ("replay_ok","archive_rotation","archive_translation","archive_status")};cp.update(model="oracle_select_A_B",oracle_source=winner["model"],diagnostic_only=True)
        oracle.append(cp)
    sums=[dict(scene=s,method=m,perm=i,**{k:("|".join(v) if isinstance(v,list) else v) for k,v in x.items()}) for (s,m,i),x in summary.items()]
    return details,sums,oracle

def legacy_replay(records,out):
    old={}
    with (PRO/"pair_results.csv").open() as f:
        for x in csv.DictReader(f):
            if x["model"]=="P4_K8" and x["dataset"]=="tp" and x["method"] in ("B","B_p1","B_p2","B_p3","B_p4"):
                old[x["pair_id"],x["method"]]=x
    checks=[]
    for x in records:
        if x["model"]!="P8" or x["method"]!="U5": continue
        name="B" if not x["perm"] else "B_p"+str(x["perm"])
        ref=old[x["pair_id"],name]
        a=ref["rotation_deg"] or None;b=ref["translation_deg"] or None
        ok=(x["permutation_sha"]==ref["permutation_sha"] and (x["normalized_solver_sha"] or "")==ref["normalized_solver_sha"] and x["status"]==ref["status"] and same(x["rotation_deg"],a) and same(x["translation_deg"],b))
        checks.append(dict(pair_id=x["pair_id"],scene=x["scene"],perm=x["perm"],old_method=name,ok=ok,old_rotation=a,new_rotation=x["rotation_deg"],old_translation=b,new_translation=x["translation_deg"],old_status=ref["status"],new_status=x["status"],old_order_sha=ref["permutation_sha"],new_order_sha=x["permutation_sha"],old_input_sha=ref["normalized_solver_sha"],new_input_sha=x["normalized_solver_sha"]))
    csvout(out/"P8_legacy_replay.csv",checks)
    return len(checks),sum(not x["ok"] for x in checks)

def auxiliary(m):
    if m in ("P6","P6_01"):
        r=next(x for x in csvin(DG/"sweep_k_thr.csv") if x["model"]=="p4_v2" and x["key"]==DIRS[m].parent.name)
        return dict(md_r0_auc10=float(r["md_auc10"]),forward_median_ms=float(r["median_ms"]),forward_p95_ms=float(r["p95_ms"]),peak_reserved_gib=float(r["infer_reserved_gib"]),source="旧诊断 MD256 原序 / 历史测速")
    if m in MODELS:
        p=DIRS[m];g=read((p.parent if m=="F8" else p)/"speed/perf.json")["clean"]
        return dict(md_r0_auc10=read(p/"eval.json")["result"]["md"]["md_auc10"],forward_median_ms=g["median_ms"],forward_p95_ms=g["p95_ms"],peak_reserved_gib=g["peak_reserved"],source="旧统一 MD256 原序 / 历史测速")
    return dict(md_r0_auc10=None,source="本次 TP 前向，缺 MD" if m!="FUSE" else "双分支缓存融合，缺端到端前向计时和MD")

def mdtable(cols,rows):
    def fmt(v):
        if isinstance(v,(float,np.floating)): return f"{v:.4f}"
        if v is None: return "缺"
        return str(v).replace("|","／")
    return "\n".join(["| "+" | ".join(cols)+" |","|"+"|".join(["---"]*len(cols))+"|",*["| "+" | ".join(map(fmt,row))+" |" for row in rows]])

def offline(out,board,summary):
    table=mdtable(["模型","方法","TP@5","TP@10","TP@20","排列SD"],[[x["model"],x["method"],x["auc5"],x["auc10"],x["auc20"],x["auc10_sd"]] for x in board])
    compressed=base64.b64encode(gzip.compress(json.dumps(summary,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode(),compresslevel=3,mtime=0)).decode()
    page="""<!doctype html><html lang=zh><meta charset=utf-8><title>TP 开发集复核</title><style>body{font:15px system-ui;margin:2em}table{border-collapse:collapse}th,td{padding:.4em;border:1px solid #ddd;white-space:nowrap}section{overflow-x:auto}input,select,button{margin:.3em}</style><h1>TP 开发集复核</h1><h2>主表</h2><section id=board></section><h2>逐对求解记录</h2><select id=model><option value="">全部模型</option></select><select id=scene><option value="">全部场景</option></select><input id=pair placeholder="pair ID"><button id=prev>上一页</button><button id=next>下一页</button><span id=status></span><section id=grid></section><script>
const board=BOARDHERE,zip="ZIPHERE"; const el=id=>document.getElementById(id);
function table(id,heads,rows){let t=document.createElement('table');for(let [i,row] of [heads,...rows].entries()){let tr=t.insertRow();for(let val of row){let c=document.createElement(i?'td':'th');c.textContent=val??'';tr.append(c)}}el(id).replaceChildren(t)}
let bcols=['model','method','n_pairs','auc5','auc10','auc20','auc10_sd','auc10_min','auc10_max'];table('board',bcols,board.map(r=>bcols.map(k=>typeof r[k]==='number'?+r[k].toFixed(5):r[k])));
(async()=>{let bytes=Uint8Array.from(atob(zip),x=>x.charCodeAt(0)),data=JSON.parse(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).text()),[h,...rows]=data;let pos=0,mi=h.indexOf('model'),si=h.indexOf('scene'),pi=h.indexOf('pair_id');for(let [id,k] of [['model',mi],['scene',si]])for(let v of [...new Set(rows.map(r=>r[k]))].sort())el(id).add(new Option(v,v));function show(){let selected=rows.filter(r=>(!el('model').value||r[mi]===el('model').value)&&(!el('scene').value||r[si]===el('scene').value)&&r[pi].includes(el('pair').value));pos=Math.min(Math.max(0,pos),Math.max(0,(Math.ceil(selected.length/50)-1)*50));table('grid',h,selected.slice(pos,pos+50));el('status').textContent=(selected.length?pos+1:0)+'–'+Math.min(pos+50,selected.length)+' / '+selected.length}for(let id of ['model','scene','pair'])el(id).oninput=()=>{pos=0;show()};el('prev').onclick=()=>{pos-=50;show()};el('next').onclick=()=>{pos+=50;show()};show()})().catch(e=>el('status').textContent=e.message)</script></html>"""
    note(out/"FINAL_TP_REPORT.html",page.replace("BOARDHERE",json.dumps(board,ensure_ascii=False)).replace("ZIPHERE",compressed))

def report(out,rows,models,external,stage,selected=None):
    states=[read(paths(out,m,r)[1]) for m in models for r in rows]
    records=[x for j in states for x in j["records"] if stage!="A" or x["method"] in COMMON]
    is_c=stage=="ABC";dest=out/"stage_A" if stage=="A" else out
    dest.mkdir(parents=True,exist_ok=True)
    if is_c:
        details,sums,oracle=complement(records,selected)
        csvout(dest/"failure_migration.csv",sums);csvout(dest/"failure_migration_pairs.csv",details)
        records.extend(oracle)
    arrays=cube(records,rows);board,scenes=tables(arrays);deltas=intervals(arrays,board,selected if is_c else None)
    csvout(dest/"leaderboard.csv",board);csvout(dest/"scene_metrics.csv",scenes);csvout(dest/"paired_deltas.csv",deltas)
    csvout(dest/"pair_results.csv",records)
    err=validate_csv(dest,rows,board,scenes)
    nlegacy,bad=legacy_replay(records,dest)
    replays=[x for x in records if x["model"] in MODELS and x["method"]=="R0" and x.get("replay_ok") is not None]
    drift=[x for x in replays if not x["replay_ok"]]
    csvout(dest/"R0_drift.csv",drift,("model","scene","pair_id","archive_status","status","archive_rotation","rotation_deg","archive_translation","translation_deg"))
    geometry=[];fusion=[];aux=[];norm=[]
    for m in models:
        subgroup=[x for x in states if x["model"]==m]
        res=auxiliary(m)
        if m not in (*MODELS,"FUSE"):
            av=[x["audit"] for x in subgroup]
            res.update(forward_median_ms=float(np.median([a["ms"] for a in av])),forward_p95_ms=float(np.percentile([a["ms"] for a in av],95)),peak_reserved_gib=max(a["peak_reserved_gib"] for a in av))
        aux.append(dict(model=m,**res))
        for s in SCENES:
            local=[x for x in subgroup if x["scene"]==s]
            g=[x["geometry"] for x in local];total=lambda k:sum(x[k] for x in g)
            geometry.append(dict(model=m,scene=s,pairs=len(g),median_matches=float(np.median([x["n"] for x in g])),matches=total("n"),valid_sampson=total("valid"),sampson_pass=total("good"),pass_ratio=total("good")/max(1,total("n")),
                **{f"{t}_coverage{i}":total(f"{t}{i}")/max(1,total(f"grid{i}")) for t in ("all","good") for i in (0,1)}))
        for x in subgroup:
            if m=="S832":
                norm.append(dict(scene=x["scene"],pair_id=x["pair_id"],**{k:x["audit"][k] for k in ("count_valid","count_after_cut","count_after_fallback","ms","peak_reserved_gib","repeat_equal")}))
            if m=="FUSE":
                p=dest/x["records"][0]["archive_npz"]
                with np.load(p) as z:
                    fusion.append(dict(scene=x["scene"],pair_id=x["pair_id"],a_model=selected,a_in=len(z["a_kept"]),b_in=len(z["b_kept"]),a_kept=int(z["a_kept"].sum()),b_kept=int(z["b_kept"].sum()),output=len(z["p"]),archive=x["records"][0]["archive_npz"]))
    csvout(dest/"geometry.csv",geometry);csvout(dest/"auxiliary.csv",aux)
    if norm: csvout(dest/"S832_norm.csv",norm)
    if is_c: csvout(dest/"fusion_audit.csv",fusion)
    lookup={(r["model"],r["method"]):r for r in board}
    p4=max(("P8","P6","P16","P6_01"),key=lambda m:lookup[m,"U5"]["auc10"])
    ranks=[x for x in board if x["method"]=="U5" and x["model"]!="oracle_select_A_B"]
    top=ranks[0]
    claimed="达到" if top["auc10"]>=20 else "未达到"
    txt=f"# TP {'完整开发集' if len(rows)==300 else 'Smoke 子集'}复核报告\n\n每场景 {len(rows)//3} 对，三场景等权。按 U5，{top['model']} 得 {top['auc10']:.4f}/100，{claimed} 20 分探索目标。冻结 P4 最高为 {p4}（{lookup[p4,'U5']['auc10']:.4f}）。\n\n"
    txt+="## 统一求解\n\n"+mdtable(["模型","方法","TP@5","TP@10","TP@20","@10 样本SD","@10 最小","@10 最大"],[[x[k] for k in ("model","method","auc5","auc10","auc20","auc10_sd","auc10_min","auc10_max")] for x in board])+"\n\n"
    txt+="## 三场景 AUC@10\n\n"+mdtable(["模型","方法",*SCENES],[[x["model"],x["method"],*[next(y["auc10"] for y in scenes if y["model"]==x["model"] and y["method"]==x["method"] and y["scene"]==s) for s in SCENES]] for x in board])+"\n\n"
    txt+="## 配对差值\n\n"+mdtable(["左","右","差值","95%下界","95%上界","判断"],[[x[k] for k in ("left","right","delta","ci_low","ci_high","interpretation")] for x in deltas])+"\n\n"
    txt+=f"## 归档复核\n\n原序回放 {len(replays)} 条，漂移 {len(drift)} 条。P8 对齐旧 B 至 B_p4 共 {nlegacy} 条，漂移 {bad} 条。原始角度、状态、排列和归一化输入哈希见对应 CSV。独立从逐对 CSV 重算主表与逐场景 AUC，最大差 {err:.3g}。\n\n"
    txt+="## 匹配几何与辅助量\n\n"+mdtable(["模型","场景","匹配中位数","Sampson≤1 比例","全部覆盖0","全部覆盖1","合格覆盖0","合格覆盖1"],[[x[k] for k in ("model","scene","median_matches","pass_ratio","all_coverage0","all_coverage1","good_coverage0","good_coverage1")] for x in geometry])+"\n\n"
    txt+=mdtable(["模型","MD256 R0@10","前向中位 ms","P95 ms","显存峰值 GiB","口径"],[[x.get(k) for k in ("model","md_r0_auc10","forward_median_ms","forward_p95_ms","peak_reserved_gib","source")] for x in aux])+"\n\n"
    if is_c:
        oracle10=lookup["oracle_select_A_B","U5"]["auc10"]
        f=lookup["FUSE","U5"]["auc10"]
        txt+=f"## 互补性与融合\n\nA={selected}，B=S832。逐排列事后 oracle U5={oracle10:.4f}，融合 U5={f:.4f}。oracle 使用真值选择，只衡量潜力。下表 U5 计数合并五次，单位是对×排列。逐次清单与极端救回 ID 见 failure_migration.csv 和 failure_migration_pairs.csv。融合保留/抑制映射位于每对 NPZ。\n\n"
        txt+=mdtable(["场景","方法","同胜","A独胜","B独胜","同败"],[[s,m,*[sum(x[k] for x in sums if x["scene"]==s and x["method"]==m) for k in ("both_pass","a_only","b_only","both_fail")]] for s in SCENES for m in ("R0","U5")])+"\n\n"
        txt+="相同 MAGSAC 与排列的 1k→10k 变化见配对差值，逐场景表可区分场景贡献。空间版分支内按置信度，FUSE 保持每个格内的交替来源先后。S832_norm.csv 记录每幅图剪枝前、0.30 剪枝后以及原生回退后的数量。\n\n"
        txt+="## 外部参照与历史附表\n\n"+mdtable(["外部模型","状态","缺项/原因","补跑命令"],[[m,x["status"],"、".join(x["missing"]),x["retry"]] for m,x in external.items()])+"\n\n历史 Phase B 的 36 对：S832 16.57，外部强基线 19.10。这两项由任务书提供。历史逐对账本与原脚本未定位，本次 S832 从官方权重、outdoor 配置与指定范数阈值重建。36 对数据独立陈列。\n\n"
    txt+="TP 14 test、MegaDepth-1500、ScanNet-1500：NOT_RUN。所有实验零训练。CPU 求解秒数见逐对表；历史 MD 与测速按原口径单列。\n"
    note(dest/("FINAL_TP_REPORT.md" if is_c else "STAGE_A_REPORT.md"),txt)
    neg=[x for x in deltas if x["delta"]<0 or x["ci_low"]<=0<=x["ci_high"]]
    note(dest/"negative_results.md","# 负结果与不确定性\n\n"+mdtable(["左","右","差值","95%下界","95%上界","判断"],[[x[k] for k in ("left","right","delta","ci_low","ci_high","interpretation")] for x in neg])+f"\n\nU5 最优 {top['auc10']:.4f}，{claimed} 20。全部几何失败保留在分母内。\n")
    if is_c:
        cols=list(dict.fromkeys(k for x in records for k in x))
        offline(dest,board,[cols,*[[x.get(k) for k in cols] for x in records]])
    return p4,dict(records=len(records),n_r0=len(replays),r0_drift=len(drift),n_old_u5=nlegacy,old_u5_drift=bad,auc_max_error=err)
