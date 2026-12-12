import time
import numpy as np
from eval_pipelines.cache_io import array_hash
from eval_pipelines.geometry import category, diagnostics, order_for, pose
from eval_pipelines.metrics import aggregate

def solver(protocol):
    backend="USAC_MAGSAC" if protocol=="m10k_space" else "USAC_PROSAC" if protocol.startswith("u") else "RANSAC"
    return backend,10000 if protocol=="m10k_space" else 1000

def trials(row,arrays,cam,protocol):
    p,q=arrays["mkpts0"],arrays["mkpts1"]
    scores=arrays.get("mconf")
    backend,cap=solver(protocol)
    stats=diagnostics(p,q,cam)
    rows=[]
    for rep in range(5 if protocol in ("r5","u5") else 1):
        order,seed=order_for(protocol,rep,row,p,scores,arrays["native_idx"])
        started=time.perf_counter()
        res=pose(p[order],q[order],cam,backend,cap,66)
        rows.append(dict(id=row["id"],legacy_id=row["legacy_id"],scene=row["scene"],protocol=protocol,trial=rep,order_sha=array_hash(order),
                         order_seed=seed,solve_ms=(time.perf_counter()-started)*1000,category=category(len(p),res["rotation_deg"],res["translation_deg"]),**stats,**res))
    return rows

def summarize(items,expected):
    result=aggregate(items,expected)
    first=[r for r in items if not r["trial"]]
    v=sum(r["sampson_valid"] for r in first)
    rates=[r["sampson_good"]/r["sampson_valid"] for r in first if r["sampson_valid"]]
    result.update(sampson_pooled=sum(r["sampson_good"] for r in first)/v if v else None,
                  sampson_pair_mean=float(np.mean(rates)) if rates else None,sampson_pairs_with_denominator=len(rates),
                  sampson_denominator=v,geometry_failures=sum(r["status"]!="ok" for r in items),solver_trials=len(items))
    return result
