import gc
import hashlib
import os
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from experiments.ccs_slim_v2_diag.diag import native
from experiments.ccs_slim_v2_diag.diag.metrics import aggregate,coverage,evaluate_points
from experiments.ccs_slim_v2_diag.diag.protocol import pair_key,receipt,verified,read,write,digest,sha
from experiments.ccs_slim_v2_diag.diag.bench import gpu_state
from experiments.ccs_slim_v2_diag.diag.profile_latency import Timeline,instrument,STAGES,summary,benchmark_ids
from experiments.ccs_slim_v2.models.matcher import EdgeBudgetError
from experiments.ccs_slim_v2.evaluation.grid import metrics
from experiments.lowtex_pro5000_hr_aug.training.runtime import MemoryPressure, is_memory_failure
from experiments.lowtex_pro5000_hr_aug.data.texture_adapter import threshold
from experiments.lowtex_pro5000_hr_aug.evaluation.datasets import load_record
from experiments.lowtex_pro5000_hr_aug.evaluation.eval_hr import upload
from experiments.lowtex_pro5000_hr_aug.models.block_router import block_ids
from experiments.lowtex_pro5000_hr_aug.utils.run_io import atomic_path
from experiments.ccs_slim_v2_repro_audit.audit.solver import solve,equal
from .audit import Audit
from .kernel_registry import frozen_kernels


def load(ctx,dom,r,side,geometry=True):
    key=pair_key(r)
    if key not in ctx.allowed[dom]: raise ValueError("outside frozen cohort")
    if dom=="tp" and (key[0] not in ("1012","1026","1029") or any(Path(r["image"+str(i)]).parts[-4]!=key[0] for i in (0,1))):
        raise ValueError("unregistered TP image")
    d,meta=load_record(ctx,{"md":"megadepth","tp":"texturepoor"}[dom],"dev",r,side,point_gt=dom=="md" and geometry)
    return dict(upload(d),audit_pair_id=r["pair_id"]),meta


def fingerprint(t):
    if isinstance(t,torch.Tensor):t=t.detach().contiguous().cpu().numpy()
    t=np.ascontiguousarray(t)
    return hashlib.sha256(str((t.dtype,t.shape)).encode()+t.tobytes()).hexdigest()


def pack(path,**arrays):
    with atomic_path(path) as tmp, tmp.open("wb") as f:np.savez_compressed(f,**arrays)


def epi_geometry(meta,p,q):
    K0,K1,T=(np.asarray(meta[k],dtype=float) for k in ("K0","K1","T_0to1"))
    x,y,z=T[:3,3]
    f=np.linalg.inv(K1).T@np.array([[0,-z,y],[z,0,-x],[-y,x,0]])@T[:3,:3]@np.linalg.inv(K0)
    a,b=(np.c_[v,np.ones(len(v))] for v in (p,q))
    l1,l0=a@f.T,b@f
    den=(l1[:,:2]**2+l0[:,:2]**2).sum(1)
    ok=(den>np.finfo(float).tiny)&(((b*l1).sum(1)**2)<=den)&(np.linalg.norm(f)>=1e-15)
    out={}
    for i,v in enumerate((p,q)):
        plan=meta["plans"][i]
        n,d=coverage(v[ok],(plan.w,plan.h))
        out.update({f"epi_cov{i}_n":n,f"epi_cov{i}_d":d,f"epi_cov{i}":n/d})
    return out


def valid_pair(path,identity):
    if not verified(path,identity):return False
    entry=read(path)["payload"]
    return (isinstance(entry,dict) and "row" in entry and path.with_suffix(".npz").name in entry.get("files",{})
            and all((path.parent/k).is_file() and sha(path.parent/k)==v for k,v in entry["files"].items()))


@frozen_kernels()
def infer(model,b,diagnostics):
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
        d=dict(b)
        model(d,diagnostics=diagnostics)
        return d


def pair_outputs(ctx,a,model,label,dom,r,side,directory,identity,guard,mechanism=False,audit=False):
    uid=digest([dom,*pair_key(r),"0to1"])
    path=directory/"pairs"/(uid+".json")
    if valid_pair(path,identity):return read(path)["payload"]["row"]
    path.parent.mkdir(parents=True,exist_ok=True)
    b,meta=load(ctx,dom,r,side)
    guard.check()
    trace=Audit() if audit else None
    if mechanism:model.router.capture=True
    try:
        with trace.instrument(model) if trace else nullcontext():
            d=infer(model,b,dom=="md")
        ops=trace.records() if trace else None
        x=native.extract(d,meta)
        p,q=x["p"],x["q"]
        row=evaluate_points(meta,p,q)
        row.update(direction="0to1",**epi_geometry(meta,p,q))
        row.update(route=d.get("route_stats",{}),n_coarse=len(d["i_idx_c"]),candidates=len(d["keys"]) if "keys" in d else None)
        files={}
        if dom=="md":
            cal=threshold(a.v2_report/"calibration",side)
            grid=path.with_suffix(".grid.npz") if mechanism else None
            with torch.no_grad():
                row.update(metrics(d,model,cal,meta["plans"][1],grid))
            if mechanism:
                from experiments.lowtex_pro5000_hr_aug.data.supervision_adapter import coarse_truth
                gt=coarse_truth(d,model.cfg)
                with np.load(grid) as ledger:
                    arrays={k:ledger[k] for k in ledger.files}
                src=torch.as_tensor(arrays["source"].astype(np.int64),device="cuda")
                w=d["hw0_c"][1]; source=block_ids(src,w)
                arrays.update(entropy=model.router.trace[0]["entropy"][source].cpu().numpy(),
                    block=d["route_pred"][source,block_ids(gt["target"][src],w)].cpu().numpy(),source_block=source.cpu().numpy())
                pack(grid,**arrays); files[grid.name]=sha(grid)
        if trace:
            row["operator_trace"]=ops
            row["forward_hashes"]={k:fingerprint(d[k]) for k in ("keys","raw_top","top","updated_scores","logp")}
        row["input_hash"]=digest({k:fingerprint(b[k]) for k in ("image0","image1","mask0","mask1")})
        row["matches_hash"]={k:fingerprint(v) for k,v in x.items()}
        row["frames"]=[str(r.get("image"+str(i),r.get("frame"+str(i),""))) for i in (0,1)]
        row["resolution"]=side
        blob=path.with_suffix(".npz")
        pack(blob,p=p,q=q,score=x["score"])
        files[blob.name]=sha(blob)
        row["meta"]=native.serialize_meta(meta)
        angles=solve(row["meta"],p,q,66)
        expected=[row["rotation_error"],row["translation_error"]] if row["solver_status"]=="ok" else None
        if not equal(angles,expected):raise ValueError("fixed seed cached pose mismatch")
        row["cached_replay"]=True
        receipt(path,identity,dict(row=row,files=files))
        return row
    finally:
        if mechanism:model.router.capture=False;model.router.trace={}


def evaluate(ctx,a,model,label,side,directory,identity,guard,domains=("md","tp"),mechanism=False,audit=False):
    model.eval()
    result={};scenes={}
    entries = {(dom, *pair_key(r)): dict(domain=dom, scene=pair_key(r)[0], pair_id=pair_key(r)[1],
                                         direction="0to1", status="pending")
               for dom in domains for r in ctx.cohorts[dom]}
    ledger = directory/"pair_coverage.json"

    def save_coverage(status):
        write(ledger, dict(identity=identity, label=label, side=side, scope=ctx.scope, status=status,
                           expected=len(entries), pairs=list(entries.values())))

    save_coverage("running")
    missing_input = None
    for dom in domains:
        cohort=ctx.cohorts[dom]
        rows=[]
        for r in tqdm(cohort,desc=f"{label} R{side} {dom}",mininterval=a.tqdm_refresh,leave=False):
            entry = entries[(dom, *pair_key(r))]
            try:
                row = pair_outputs(ctx,a,model,label,dom,r,side,directory,identity,guard,mechanism,audit)
            except FileNotFoundError as exc:
                entry.update(status="input_error", reason=str(exc))
                missing_input = exc
                save_coverage("incomplete")
                continue
            except Exception as exc:
                if isinstance(exc, EdgeBudgetError):
                    entry.update(status="edge_budget_exceeded", reason=str(exc), route=exc.record)
                elif isinstance(exc, MemoryPressure) or is_memory_failure(exc):
                    entry.update(status="resource_error", reason=str(exc))
                elif isinstance(exc, OSError):
                    entry.update(status="io_error", reason=str(exc))
                else:
                    entry.update(status="implementation_error", reason=repr(exc))
                save_coverage("incomplete")
                raise
            entry.update(status=row["solver_status"], matches=row["n_matches"])
            rows.append(row)
        if len(rows)==len(cohort):
            z,scene=aggregate(rows,list(map(pair_key,cohort)),dom)
            if not z["complete"]:raise ValueError("incomplete expected cohort")
            result[dom]=z; scenes[dom]=scene
    if missing_input is not None:
        save_coverage("incomplete")
        raise FileNotFoundError(f"incomplete development evaluation; per-pair coverage: {ledger}") from missing_input
    out=dict(identity=identity,label=label,side=side,scope=ctx.scope,result=result,scenes=scenes)
    write(directory/"eval.json",out)
    save_coverage("complete")
    md,tp=result.get("md",{}),result.get("tp",{})
    print(f"{label} R{side} MD@10={md.get('md_auc10')} TP@10={tp.get('tp_auc10')} "
          f"1012/1026/1029={[tp.get('tp_'+s+'_auc10') for s in ('1012','1026','1029')]} "
          f"Epi={tp.get('tp_epi_consist')} LT={md.get('lt_pct')} Halo={md.get('halo_pct')} "
          f"matcher=N/A reserved={torch.cuda.max_memory_reserved()/2**30:.3f} GiB",flush=True)
    return out


def eval_signature(base):
    from experiments.lowtex_pro5000_hr_aug.utils.run_io import digest as checkpoint_digest
    return checkpoint_digest([base["forward"], base["solver_protocol"], base["samples"], base["hardware"]])


def group_eval_key(stage_id, group, side, checkpoint_sha, scope, signature):
    from experiments.lowtex_pro5000_hr_aug.utils.run_io import digest as checkpoint_digest
    return checkpoint_digest([stage_id, group, side, checkpoint_sha, scope, signature])


def timing_settings(base):
    scope = base["cohort"]
    warm, repeats = (1, 1) if scope == "smoke" else (30, 3)
    ids = [list(pair) for pair in benchmark_ids(base["samples"]["md"], scope)]
    return dict(warm=warm, repeats=repeats, ids=ids, fp16=True, batch=1, res=1216,
                gpu=base["hardware"], forward=base["forward"],
                sync="GPU input ready to matcher output synchronized", stages=list(STAGES))


def timing_valid(folder, identity, settings):
    path = folder/"perf.json"
    if not path.is_file():
        return False
    try:
        perf = read(path)
        key = digest([identity, settings])
        if perf["identity"] != key or perf["settings"] != settings:
            return False
        ids = {(digest([scene, pair, j])+".json"): (str(pair), j)
               for scene, pair in settings["ids"] for j in range(settings["repeats"])}
        for mode in ("clean", "profile"):
            samples = {p.name: p for p in (folder/mode).glob("*.json")}
            if set(samples) != set(ids) or perf[mode]["n"] != len(ids):
                return False
            measured = []
            for name in ids:  # Same manifest/repeat order as the original CUDA measurements.
                path = samples[name]
                if not verified(path, key):
                    return False
                row = read(path)["payload"]
                if (str(row["pair_id"]), row["repeat"]) != ids[name]:
                    return False
                measured.append(row)
            times = [r["ms"] for r in measured]
            expected = dict(median_ms=float(np.median(times)), p95_ms=float(np.percentile(times,95)),
                            peak_allocated=max(r["allocated"] for r in measured),
                            peak_reserved=max(r["reserved"] for r in measured),
                            segments=summary(measured) if mode=="profile" else {})
            if any(perf[mode][k]!=v for k,v in expected.items()):
                return False
        return True
    except (KeyError, TypeError, OSError, ValueError):
        return False


@frozen_kernels()
def benchmark(ctx,a,model,label,directory,identity,guard):
    rows=benchmark_ids(ctx.cohorts["md"],ctx.scope)
    settings=timing_settings(ctx.base)
    warm,repeats=settings["warm"],settings["repeats"]
    key=digest([identity,settings])
    model.eval()
    result={}
    for profile in (False,True):
        name="profile" if profile else "clean"
        folder=directory/name
        before=gpu_state(); samples=[]
        gc.collect();torch.cuda.empty_cache()
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
            for j in range(warm):
                b,_=load(ctx,"md",rows[j%len(rows)],1216,False)
                model(b,diagnostics=False);del b
            torch.cuda.synchronize()
            for r in tqdm(rows,desc=label+" "+name,mininterval=a.tqdm_refresh,leave=False):
                for j in range(repeats):
                    path=folder/(digest([*pair_key(r),j])+".json")
                    if verified(path,key):samples.append(read(path)["payload"]);continue
                    guard.check()
                    b,_=load(ctx,"md",r,1216,False)
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                    spans=None
                    if profile:
                        t=Timeline(torch.cuda)
                        with instrument(model,t):
                            t.mark("other_postprocess");model(b,diagnostics=False);spans=t.finish()
                        ms=spans["total"]
                    else:
                        start=time.perf_counter();model(b,diagnostics=False);torch.cuda.synchronize()
                        ms=1000*(time.perf_counter()-start)
                    sample=dict(pair_id=r["pair_id"],repeat=j,ms=ms,segments=spans,
                       allocated=torch.cuda.max_memory_allocated()/2**30,reserved=torch.cuda.max_memory_reserved()/2**30,route=b.get("route_stats",{}))
                    receipt(path,key,sample);samples.append(sample);del b
        result[name]=dict(median_ms=float(np.median([x["ms"] for x in samples])),p95_ms=float(np.percentile([x["ms"] for x in samples],95)),
                         peak_allocated=max(x["allocated"] for x in samples),peak_reserved=max(x["reserved"] for x in samples),
                         segments=summary(samples) if profile else {},before=before,after=gpu_state(),n=len(samples))
    write(directory/"perf.json",dict(identity=key,settings=settings,**result))
    return result
