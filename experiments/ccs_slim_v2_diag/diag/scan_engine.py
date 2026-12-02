"""Full-prefix replays are scoped to one image pair and K; only compact match exports persist."""
from pathlib import Path
import time
import traceback
import numpy as np
import torch
from . import native
from .metrics import evaluate_points,aggregate
from .protocol import digest,read,write,pair_key,cohort,receipt,verified,DOMAINS
from .store import PairStore,blob
from .sweep_k_thr import Config,top_indices


def stage_store(ctx,model,c):
    return PairStore(ctx.out/"pairs"/model/c.key,digest([ctx.identity,model,c.record()]))


def progress(label,done,total,start,extra=""):
    if done<=2 or done%20==0 or done==total:
        elapsed=time.monotonic()-start
        print(f"{label} {done}/{total} elapsed={elapsed:.1f}s ETA={elapsed*(total-done)/max(done,1):.1f}s {extra}",flush=True)


def audited_default(ctx,model,c):
    path=ctx.out/"default_equivalence.json"
    ident=digest([ctx.identity,"original-vs-adapter",c.record()])
    checks={k:cohort(v,k,"smoke") for k,v in ctx.cohorts.items()}
    if verified(path,ident):
        old=read(path)["payload"]
        if old["status"]=="PASS" and len(old["pairs"])==8:return old
    evidence=[]
    for dom,records in checks.items():
        for r in records:
            b,meta=native.load_pair(ctx,dom,r)
            native_out=native.forward(model,b,dom=="md")
            first=native.extract(native_out,meta)
            from experiments.lowtex_pro5000_hr_aug.evaluation.eval_hr import capped_indices
            capped_ref=capped_indices(native_out,first["live"])
            orig=native.original_pose(meta,first["p"],first["q"])
            del native_out
            candidate=native.forward(model,b,dom=="md",c)
            second=native.extract(candidate,meta)
            actual=evaluate_points(meta,second["p"],second["q"])
            diff=native.compare(first,second)
            if not np.array_equal(capped_ref,top_indices(second["score"],1000)):
                diff["native_capped_1000"]="fine confidence ranking mismatch"
            if (orig["error"] is None)!=(actual["pose_error"] is None) or (orig["error"] is not None and abs(orig["error"]-actual["pose_error"])>1e-6):
                diff["pose"]=[orig["error"],actual["pose_error"]]
            if diff:
                artifact=ctx.out/"differences"/(digest([dom,pair_key(r)])+".npz")
                blob(artifact,{**{"ref_"+k:v for k,v in first.items()},**{"diag_"+k:v for k,v in second.items()}})
            evidence.append(dict(domain=dom,pair_id=r["pair_id"],scene=r["scene"],coarse=len(first["ci"]),fine=len(first["p"]),
                                 solver_status=actual["solver_status"],pose_error=actual["pose_error"],differences=diff))
            del candidate,b
    val=dict(status="PASS" if all(not r["differences"] for r in evidence) else "MISMATCH",pairs=evidence,
             coordinate_atol_px=.001,confidence_atol=1e-5,pose_atol_deg=1e-6,indices="exact",seed=66)
    receipt(path,ident,val)
    return val


def reference_set(ctx,domain):
    stage=ctx.v2out/"p4_v2/R1216"
    info=read(stage/"selected"/(DOMAINS[domain]+".json"))
    table=stage/info["pair_records"]
    import json
    with table.open() as f:
        return {(str(r["scene"]),str(r["pair_id"])):r for line in f if (r:=json.loads(line))},info


def baseline_status(ctx,stats,stores,c,equiv):
    result=dict(status="PASS",equivalence=equiv["status"],mode=ctx.mode,domains={})
    valid=equiv["status"]=="PASS" and stats["complete"]
    historical=True
    for dom,rows in ctx.cohorts.items():
        old,info=reference_set(ctx,dom)
        expected=list(map(pair_key,rows))
        meta=dict(expected=len(rows),identity_covered=all(k in old for k in expected),
                  pose_source=info.get("pair_records"),historical_auc10=info["scene_equal"]["auc@10"])
        diffs=[]
        for r,k in zip(rows,expected):
            val=stores.get(dom,r)
            if not val or k not in old:continue
            a=val["row"];b=old[k];x=a["pose_error"];y=b.get("error")
            if (x is None)!=(y is None) or (x is not None and abs(x-y)>1e-6) or a["n_matches"]!=b["matches"]:
                diffs.append(dict(scene=k[0],pair_id=k[1],matches=[a["n_matches"],b["matches"]],pose=[x,y]))
        meta["pair_differences"]=diffs
        if ctx.mode=="full":
            meta["identity_covered"] &= set(old)==set(expected)
            for t in (5,10,20):
                observed=stats.get(f"{dom}_auc{t}")
                delta=None if observed is None else observed-info["scene_equal"][f"auc@{t}"]
                meta[f"auc{t}_delta"]=delta
                historical &= delta is not None and abs(delta)<=ctx.protocol["historical_auc_atol_points"]
        valid &= meta["identity_covered"]
        result["domains"][dom]=meta
        historical &= meta["identity_covered"] and not diffs
    result["status"]="PASS" if valid else "MISMATCH"
    result["historical_status"]=("REPRODUCED" if historical else "OUTPUT_DIFFERENCES") if ctx.mode=="full" else "SMOKE_SUBSET"
    write(ctx.out/"baseline_reproduction.json",result)
    return result


def gather(ctx,model,c,domains=("md","tp")):
    store=stage_store(ctx,model,c); output={};scenes={};all_rows=[]
    for dom in domains:
        exp=ctx.cohorts[dom]
        records=[x["row"] for r in exp if (x:=store.get(dom,r)) is not None]
        val,sc=aggregate(records,[pair_key(r) for r in exp],dom)
        output.update({k:v for k,v in val.items() if k not in ("complete","pairs","failures","zero_matches","matches_q")})
        for key in ("complete","pairs","failures","zero_matches","matches_q"):
            output[f"{dom}_{key}"]=val.get(key)
        scenes[dom]=sc;all_rows+=records
    output.update(c.record(),model=model,complete=all(output[d+"_complete"] for d in domains),
                  top_n_triggered=sum(r.get("top_n_triggered",False) for r in all_rows),
                  forward_count=sum(r.get("forwards",0) for r in all_rows),
                  cache_hits=sum(r.get("replay_hit",False) for r in all_rows),
                  fallback_count=sum(r.get("fallback",False) for r in all_rows),
                  pair_work_seconds=sum(r.get("work_s",0) for r in all_rows))
    if len(domains)!=2:
        scope="_".join(domains)
        write(ctx.out/"scenes"/model/(c.key+"_"+scope+".json"),scenes)
    else:
        write(ctx.out/"scenes"/model/(c.key+".json"),scenes)
    return output


def unique_configs(configs):return list(dict.fromkeys(configs))


def scan(ctx,model,name,configs,default,domains=("md","tp")):
    from experiments.ccs_slim_v2.evaluation.grid import metrics as grid_metrics
    from .audit_false_positives import observations
    configs=unique_configs(configs)
    if len({(c.k,c.residual) for c in configs})!=1:
        raise ValueError("prefix cannot cross router K or graph ablations")
    stores={c:stage_store(ctx,name,c) for c in configs}
    trace=ctx.out/"replay_checks"/(name+"_"+configs[0].key+"_"+digest([c.key for c in configs])[:8]+".json")
    ident=digest([ctx.identity,[c.key for c in configs],"threshold-replay"])
    validation=read(trace)["payload"] if verified(trace,ident) else {}
    fallback={c.key for c in configs if any(d.get("differences") for d in validation.get(c.key,[]))}
    total=sum(len(ctx.cohorts[k]) for k in domains);start=time.monotonic();count=0
    for dom in domains:
        for pos,row in enumerate(ctx.cohorts[dom]):
            count+=1
            missing=[c for c in configs if not stores[c].get(dom,row)]
            if not missing:continue
            b,meta=native.load_pair(ctx,dom,row)
            prefix=None;before=None
            for c in missing:
                t0=time.monotonic();forwards=0;replayed=False;fell=False
                try:
                    direct=prefix is None or c.key in fallback or model.router is None
                    if direct:
                        work=native.forward(model,b,dom=="md",c);forwards=1
                        if prefix is None:
                            prefix=work;before=native.unfiltered_count(work)
                    else:
                        work=native.forward(model,b,dom=="md",c,prefix)
                        replayed=True
                    export=native.extract(work,meta)
                    if replayed and sum(q["domain"]==dom for q in validation.get(c.key,[]))<2:
                        truth=native.forward(model,b,dom=="md",c);forwards+=1
                        ref=native.extract(truth,meta);diff=native.compare(ref,export)
                        validation.setdefault(c.key,[]).append(dict(domain=dom,position=pos,pair_id=row["pair_id"],differences=diff))
                        receipt(trace,ident,validation)
                        if diff:
                            work=truth;export=ref;fallback.add(c.key);fell=True;replayed=False
                        del truth
                    scored=evaluate_points(meta,export["p"],export["q"])
                    scored.update(n_before_top=len(export["p"]),coarse_before_thr=before,coarse_after_thr=len(export["ci"]),
                                  raw_edges=work.get("route_stats",{}).get("raw_edges"),unique_edges=work.get("route_stats",{}).get("deduplicated_edges"),
                                  effective_thr=float(c.thr),effective_k=c.k,top_n_triggered=False)
                    if dom=="md":
                        with torch.inference_mode():
                            scored.update(grid_metrics(work,model,ctx.texture,meta["plans"][1]))
                    arrays={k:export[k] for k in ("p","q","score")}
                    if dom=="md" and (name=="P2" or name=="p4_v2" and c.k in (8,16) and c.thr==default and c.residual==1):
                        geo=observations(work,meta,model,export,ctx.texture)
                        arrays.update({f"{level}_{k}":v for level,obs in geo.items() for k,v in obs.items()})
                    scored.update(forwards=forwards,replay_hit=replayed,fallback=fell,work_s=time.monotonic()-t0)
                    stores[c].save(dom,row,scored,native.serialize_meta(meta),arrays)
                    if pos==0:
                        print(f"{name} requested={c.record()} effective K={c.k} thr={c.thr:g} MNN before={before} after={len(export['ci'])} solver={len(export['p'])}",flush=True)
                    del work
                except Exception:
                    write(stores[c].path(dom,row).with_suffix(".error.json"),dict(error=traceback.format_exc(),pair=row["pair_id"],config=c.record()))
                    raise
            del b,prefix
            progress(name+" "+",".join(c.key for c in configs),count,total,start)
    return {c:gather(ctx,name,c,domains) for c in configs}


def truncated(ctx,model,source,configs):
    parent=stage_store(ctx,"p4_v2",source)
    reports={}
    for c in configs:
        if c==source:continue
        store=stage_store(ctx,"p4_v2",c)
        checkpath=ctx.out/"replay_checks"/(c.key+"_top.json")
        ident=digest([ctx.identity,c.key,"top"])
        checks=read(checkpath)["payload"] if verified(checkpath,ident) else []
        use_cache=not any(x["diff"] for x in checks)
        for dom,records in ctx.cohorts.items():
            for pos,r in enumerate(records):
                if store.get(dom,r):continue
                old=parent.get(dom,r)
                if old is None:continue
                t=time.monotonic()
                z=parent.arrays(dom,r);p,q,s=(z[k] for k in ("p","q","score"));meta=native.restore_meta(old["meta"])
                ids=top_indices(s,c.top_n);calls=0
                if not use_cache or sum(q["domain"]==dom for q in checks)<2:
                    b,meta=native.load_pair(ctx,dom,r)
                    work=native.forward(model,b,dom=="md",source);refs=native.extract(work,meta)
                    idx=top_indices(refs["score"],c.top_n);calls=1
                    diff=(not np.array_equal(ids,idx) or s.shape!=refs["score"].shape or not np.allclose(s,refs["score"],rtol=0,atol=1e-5)
                          or not np.allclose(p[ids],refs["p"][idx],rtol=0,atol=.001) or not np.allclose(q[ids],refs["q"][idx],rtol=0,atol=.001))
                    checks.append(dict(domain=dom,pair=r["pair_id"],diff=bool(diff)));receipt(checkpath,ident,checks)
                    if diff or not use_cache:
                        use_cache=False;p,q,s,ids=refs["p"],refs["q"],refs["score"],idx
                    del b,work
                row=dict(old["row"],**{})
                row.update(evaluate_points(meta,p[ids],q[ids]),n_before_top=len(p),top_n_triggered=len(p)>c.top_n,
                           forwards=calls,replay_hit=use_cache,fallback=not use_cache,work_s=time.monotonic()-t)
                store.save(dom,r,row,native.serialize_meta(meta))
        reports[c]=gather(ctx,"p4_v2",c)
    return reports
