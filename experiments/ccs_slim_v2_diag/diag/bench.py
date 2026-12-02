"""Replay-free, batch-one R1216 timing. Only one model is retained for each comparison."""
import gc
import subprocess
import time
import numpy as np
import torch
from . import native
from .profile_latency import Timeline,instrument,benchmark_ids,summary,distribution,peak_gib
from .protocol import digest,read,write,verified,receipt,pair_key
from .scan_engine import progress
from .sweep_k_thr import applied


def gpu_state():
    fields={}
    for k,query in (("gpu","--query-gpu=index,uuid,name,driver_version,pstate,clocks.current.sm,utilization.gpu,memory.total,memory.free"),
                    ("compute","--query-compute-apps=gpu_uuid,pid,used_gpu_memory")):
        try:
            fields[k]=subprocess.check_output(["nvidia-smi",query,"--format=csv,noheader"],text=True,timeout=10).strip().splitlines()
        except (OSError,subprocess.SubprocessError) as e:fields[k]=[str(e)]
    return fields


def benchmark(ctx,model,name,c,segments=False):
    rows=benchmark_ids(ctx.cohorts["md"],ctx.mode)
    warm,repeats=(30,3) if ctx.mode=="full" else (1,1)
    label=f"{name}_{c.key}_{'segments' if segments else 'clean'}"
    directory=ctx.out/"timings"/label
    ident=digest([ctx.identity,label,rows,warm,repeats])
    expected={(str(r["pair_id"]),i) for r in rows for i in range(repeats)}
    path=directory/"complete.json"
    cached={}
    for p in directory.glob("samples/*.json"):
        if verified(p,ident):
            x=read(p)["payload"]
            k=x["pair_id"],x["repeat"]
            if k in expected:cached[k]=x
    if set(cached)==expected and verified(path,ident):
        return read(path)["payload"],list(cached.values())
    env=gpu_state();gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    initial=torch.cuda.memory_reserved()/1024**3
    with torch.inference_mode(),applied(model,c),torch.autocast("cuda",dtype=torch.float16):
        for i in range(warm):
            b,_=native.load_pair(ctx,"md",rows[i%len(rows)],geometry=False)
            model(b,diagnostics=False);del b
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.monotonic()
        for r in rows:
            for i in range(repeats):
                k=str(r["pair_id"]),i
                if k in cached:continue
                b,_=native.load_pair(ctx,"md",r,geometry=False)
                # Transfer, RANSAC, ranking solver inputs and file IO are outside both timing scopes.
                torch.cuda.synchronize()
                if segments:
                    t=Timeline(torch.cuda)
                    with instrument(model,t):
                        t.mark("other_postprocess");model(b,diagnostics=False);measured=t.finish()
                    ms=measured["total"]
                else:
                    tic=time.perf_counter();model(b,diagnostics=False);torch.cuda.synchronize()
                    ms=1000*(time.perf_counter()-tic);measured=None
                stats=b.get("route_stats",{})
                sample=dict(pair_id=k[0],repeat=i,ms=ms,segments=measured,peak_gib=peak_gib(torch.cuda),
                            raw_edges=stats.get("raw_edges"),unique_edges=stats.get("deduplicated_edges"))
                receipt(directory/"samples"/(digest(k)+".json"),ident,sample);cached[k]=sample
                del b
                progress(label,len(cached),len(expected),start)
    result=list(cached.values())
    vals=distribution([r["ms"] for r in result])
    def avg(key):
        valid=[r[key] for r in result if r[key] is not None]
        return float(np.mean(valid)) if valid else None
    out=dict(model=name,**c.record(),median_ms=vals["median"],p95_ms=vals["p95"],mean_ms=vals["mean"],
             infer_reserved_gib=max(r["peak_gib"] for r in result),start_reserved_gib=initial,avg_raw_edges=avg("raw_edges"),
             avg_unique_edges=avg("unique_edges"),pairs=len(rows),warmup=warm,repeats=repeats,samples=len(result),
             settings="uncached matcher, FP16, batch 1, R1216, device transfer complete, solver and Top-N excluded",
             gpu_before=env,gpu_after=gpu_state(),segments=summary(result) if segments else {})
    receipt(path,ident,out)
    return out,result
