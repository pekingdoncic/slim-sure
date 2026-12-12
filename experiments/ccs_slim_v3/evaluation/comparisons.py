"""Paired TP/MD order controls and the fixed historical 1029 migration cohort."""
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from experiments.ccs_slim_v2_diag.diag.protocol import csvfile,digest,read,write,receipt,verified,sha
from experiments.ccs_slim_v2_repro_audit.audit.audit_1029 import CLASSES,classify
from experiments.ccs_slim_v2_repro_audit.audit.solver import solve,equal
from experiments.lowtex_pro5000_hr_aug.evaluation.pose import auc

COMPARISONS=(("adaptive","fixed8"),("adaptive_texdrop","adaptive"),("adaptive","P4_v2"),("fixed8_texdrop","fixed8"))
SEED=66


def order(domain,key,direction,index,n):
    seed=int(digest(["v3-order",domain,*key,direction,index])[:32],16)
    return np.random.default_rng(seed).permutation(n)


def measure_orders(args):
    file,cache,domain,count=args
    cv2.setNumThreads(1)
    payload=read(file)["payload"];row=payload["row"]
    key=(row["scene_id"],row["pair_id"]);direction=row["direction"]
    blob=file.with_suffix(".npz")
    if sha(blob)!=payload["files"][blob.name]:raise ValueError("corrupt match export")
    identity=digest([sha(file),payload["files"][blob.name],count,SEED,sha(__file__)])
    dest=cache/(digest([domain,*key,direction])+".json")
    if verified(dest,identity):return (domain,*key,direction),read(dest)["payload"]
    saved=[row["rotation_error"],row["translation_error"]] if row["solver_status"]=="ok" else None
    with np.load(blob) as v:
        p,q=v["p"],v["q"]
        original=solve(row["meta"],p,q,SEED)
        if not equal(original,saved):raise ValueError(f"cached seed-66 replay mismatch for {key}")
        values=[max(original) if original is not None else None]
        for i in range(count):
            ix=order(domain,key,direction,i,len(p))
            angles=solve(row["meta"],p[ix],q[ix],SEED)
            values.append(max(angles) if angles is not None else None)
    receipt(dest,identity,values)
    return (domain,*key,direction),values


def per_scene(keys,values):
    scenes=defaultdict(list)
    for k,x in zip(keys,values):scenes[k[1]].append(x)
    out={s:auc(v)["auc@10"] for s,v in scenes.items()}
    return dict(out,scene_equal=float(np.mean(list(out.values())))) if out else {}


def order_controls(directory,sets,scope):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from tqdm import tqdm
    count=2 if scope=="smoke" else 10
    result=[];series={}
    def evaluate(executor):
        for name,rows in sets.items():
            jobs=[(f,directory/"order_cache"/name,d,count) for (d,*_),(_,f) in rows.items()]
            it=map(measure_orders,jobs) if executor is None else executor.map(measure_orders,jobs,chunksize=1)
            series[name]=dict(tqdm(it,total=len(jobs),desc="seed 66 "+name,mininterval=2,leave=False))
    if scope=="smoke":evaluate(None)
    else:
        with ProcessPoolExecutor(max_workers=8,mp_context=get_context("spawn")) as pool:evaluate(pool)
    for new,old in COMPARISONS:
        if new not in series or old not in series:continue
        if set(series[new])!=set(series[old]):raise ValueError("order sensitivity requires pair-direction alignment")
        for dom in ("tp","md"):
            keys=sorted(k for k in series[new] if k[0]==dom)
            for n in range(-1,count):
                for_model=lambda m:per_scene(keys,[series[m][k][n+1] for k in keys])
                a,b=for_model(new),for_model(old)
                for scene in a:
                    result.append(dict(comparison=f"{new}-{old}",domain=dom,scene=scene,scope=scope,permutation=n,
                        input_order="original" if n<0 else "permuted",direction="0to1",solver_seed=SEED,
                        pairs=len(keys) if scene=="scene_equal" else sum(k[1]==scene for k in keys),
                        new_auc10=a[scene],reference_auc10=b[scene],delta_points=a[scene]-b[scene]))
    csvfile(directory/"order_sensitivity.csv",result,("comparison","domain","scene","permutation","solver_seed","delta_points"))
    return result


def historical_1029(path):
    with Path(path).open() as f:
        rows={r["pair_id"]:r["category"] for r in csv.DictReader(f) if r["config"]=="k16_t0.1_nall_r1" and r["scene"]=="1029"}
    ids={k for k,c in rows.items() if c=="both_fail"}
    if len(rows)!=100 or len(ids)!=93:raise ValueError("historical 1029 register must contain 100 / 93 fixed IDs")
    return set(rows),ids


def migrations(directory,sets,oldfile,scope):
    all_ids,fixed=historical_1029(oldfile)
    matrices=[];geometry=[]
    comparisons=list(COMPARISONS)+[(g,"P4_v2") for g in ("fixed8","adaptive_texdrop","fixed8_texdrop")]
    for new,old in comparisons:
        if new not in sets or old not in sets:continue
        rows={m:{k[2]:row for k,(row,f) in sets[m].items() if k[0]=="tp" and k[1]=="1029" and k[3]=="0to1"} for m in (new,old)}
        if set(rows[new])!=set(rows[old]) or not set(rows[new])<=all_ids:raise ValueError("1029 pair/direction mismatch")
        for scope_name,cohort in (("all_100",all_ids),("old_P4_both_fail_93",fixed)):
            ids=sorted(cohort & set(rows[new]));cells=defaultdict(list)
            if scope=="full" and len(ids)!=len(cohort):raise ValueError("incomplete full 1029 migration")
            for i in ids:cells[classify(rows[old][i]),classify(rows[new][i])].append(i)
            common=dict(comparison=f"{new}-{old}",scope=scope,cohort=scope_name,expected=len(cohort),observed=len(ids),direction="0to1")
            for c0 in CLASSES:
                for c1 in CLASSES:
                    at=cells[c0,c1]
                    matrices.append(dict(common,reference_class=c0,new_class=c1,count=len(at),pair_ids=at,
                         rescued_ids=at if c1==CLASSES[-1] and c0!=c1 else [],lost_ids=at if c0==CLASSES[-1] and c0!=c1 else []))
            rescued=[i for i in ids if classify(rows[old][i])!=CLASSES[-1] and classify(rows[new][i])==CLASSES[-1]]
            lost=[i for i in ids if classify(rows[old][i])==CLASSES[-1] and classify(rows[new][i])!=CLASSES[-1]]
            for name,role in ((new,"new"),(old,"reference")):
                rr=[rows[name][i] for i in ids];passed=sum(r["epi_n"] for r in rr);n=sum(r["epi_d"] for r in rr)
                geo=dict(common,model=name,role=role,eligible_epi_points=passed,matches_evaluable=n,epi_pooled=passed/n if n else None,
                         epi_pair_mean=float(np.mean([r["epi"] for r in rr if r["epi"] is not None])) if any(r["epi"] is not None for r in rr) else None,
                         final_successes=sum(classify(r)==CLASSES[-1] for r in rr),rescued=len(rescued),lost=len(lost),rescued_ids=rescued,lost_ids=lost)
                for prefix in ("cov","epi_cov"):
                    for d in (0,1):
                        k=f"{prefix}{d}";cnt=sum(r[k+"_n"] for r in rr);den=sum(r[k+"_d"] for r in rr)
                        geo.update({k+"_cells":cnt,k+"_den":den,k+"_pooled":cnt/den if den else None,
                                    k+"_pair_mean":float(np.mean([r[k] for r in rr])) if rr else None})
                geometry.append(geo)
    csvfile(directory/"1029_migration.csv",matrices,("comparison","cohort","reference_class","new_class","count","pair_ids"))
    csvfile(directory/"1029_geometry.csv",geometry,("comparison","cohort","model","observed","expected","eligible_epi_points"))
    write(directory/"1029_frozen_ids.json",dict(all=sorted(all_ids),old_both_fail=sorted(fixed),sha256=sha(oldfile)))
    return matrices,geometry


def associated_groups(rows):
    parent=list(range(len(rows)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    seen={}
    for j,r in enumerate(rows):
        for im in r["frames"]:
            if im:
                if im in seen:parent[find(j)]=find(seen[im])
                else:seen[im]=j
    groups=defaultdict(list)
    for i in range(len(rows)):groups[find(i)].append(i)
    return list(groups.values())


def interval(a,b):
    keys=sorted(k for k in a if k[0]=="tp")
    if not keys or set(keys)!={k for k in b if k[0]=="tp"}:return None
    rng=np.random.default_rng(166);by_scene={};samples=[]
    for s in sorted({k[1] for k in keys}):
        ks=[k for k in keys if k[1]==s];left=[a[k][0] for k in ks];right=[b[k][0] for k in ks]
        groups=associated_groups(left)
        rule="shared_frame_components"
        sizes=[len(g) for g in groups]
        if len(groups)==1:groups=[[i] for i in range(len(ks))];rule="pair_fallback_one_component"
        bags={str(Path(im).parent) for row in left for im in row["frames"] if im}
        by_scene[s]=dict(rule=rule,connected_sizes=sizes,image_directories=len(bags),shared_frames=any(n>1 for n in sizes))
        errors=[np.array([np.inf if r["pose_error"] is None else r["pose_error"] for r in rr]) for rr in (left,right)]
        draws=[]
        for _ in range(2000):
            ids=np.concatenate([groups[i] for i in rng.integers(len(groups),size=len(groups))])
            draws.append(auc(errors[0][ids])["auc@10"]-auc(errors[1][ids])["auc@10"])
        samples.append(draws)
    ci=np.percentile(np.mean(samples,axis=0),[2.5,97.5])
    return dict(low=float(ci[0]),high=float(ci[1]),scenes=by_scene,seed=166,replicates=2000,
                interpretation="conditional on the three fixed TP scenes and one training run")
