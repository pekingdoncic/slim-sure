"""CPU-only replay on audited original-image correspondences."""
from collections import defaultdict
from itertools import zip_longest
import time
import types

import cv2
from tpbase import *

COMMON=("R0","R5","U0","U5")
EXTRA=("U_space","M1k_5","M1k_space","M10k_5","M10k_space")
FIVE={"R5","U5","M1k_5","M10k_5"}

def spatial(p,score,native=None):
    native=np.arange(len(p)) if native is None else native
    priority=native if score is None else np.lexsort((native,-np.asarray(score,dtype=np.float64)))
    groups=defaultdict(list)
    cells=np.floor(p/32).astype(np.int32)
    for i in priority:
        x,y=cells[i]
        groups[(y,x)].append(i)
    groups=[groups[k] for k in sorted(groups)]
    return np.fromiter((i for batch in zip_longest(*groups) for i in batch if i is not None),np.int32,count=len(p)) if groups else np.empty(0,np.int32)

def fuse(a,b):
    sources=(a,b)
    order=[spatial(x["p"],x["score"]) for x in sources]
    # Bucket by the first endpoint only. Confirm exact Euclidean radius in both images.
    buckets=defaultdict(list)
    p=[];q=[];scores=[];branch=[];native=[]
    mapping=[np.empty(len(x["p"]),np.int32) for x in sources]
    kept=[np.zeros(len(x["p"]),bool) for x in sources]
    for step in zip_longest(*order):
        for side,ix in enumerate(step):
            if ix is None:
                continue
            src=sources[side]
            xy,uv=src["p"][ix],src["q"][ix]
            x,y=np.floor(xy/2).astype(int)
            duplicates=[]
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    for j in buckets.get((x+dx,y+dy),()):
                        if (p[j][0]-xy[0])**2+(p[j][1]-xy[1])**2<=4 and (q[j][0]-uv[0])**2+(q[j][1]-uv[1])**2<=4:
                            duplicates.append(j)
            if duplicates:
                mapping[side][ix]=min(duplicates)
                continue
            j=len(p);buckets[(x,y)].append(j);mapping[side][ix]=j;kept[side][ix]=True
            p.append(xy);q.append(uv);scores.append(src["score"][ix]);branch.append(side);native.append(ix)
    return dict(p=np.asarray(p,np.float64).reshape(-1,2),q=np.asarray(q,np.float64).reshape(-1,2),score=np.asarray(scores),
        source_branch=np.asarray(branch,np.int8),source_native_index=np.asarray(native,np.int32),
        a_to_fused=mapping[0],b_to_fused=mapping[1],a_kept=kept[0],b_kept=kept[1])

class HighCap(sc.CapturedCV):
    def findEssentialMat(self,p,q,camera,*,threshold,prob,method):
        self.solver_sha=sc.ordered_sha(p,q)
        self.threshold=float(threshold)
        e,mask=cv2.findEssentialMat(p,q,camera,method=self.method,prob=prob,threshold=threshold,maxIters=10000)
        if mask is not None:
            self.est=mask.reshape(-1).copy()
        return e,mask

highsolve=types.FunctionType(sc.solve_ordered.__code__,dict(sc.solve_ordered.__globals__,CapturedCV=HighCap))
def scheme(name):
    solver="USAC_MAGSAC" if name.startswith("M") else "USAC_PROSAC" if name.startswith("U") else "RANSAC"
    ordering="random" if name in FIVE else "space" if name.endswith("space") else "native"
    return solver,ordering,10000 if name.startswith("M10k") else 1000

def order_for(name,rep,m,r,a):
    solver,ordering,cap=scheme(name)
    spec=sc.Method(name,solver,ordering,rep)
    if ordering=="space":
        return spatial(a["p"],None if m=="FUSE" or not np.isfinite(a["score"]).all() else a["score"]),None
    info=dict(dataset="tp",scene=str(r["scene"]),pair_id=r["pair_id"],direction="0to1")
    ix,details,_=sc.rank_inputs(spec,info,a)
    return ix,details.get("order_seed_hex")

def geom(a,mm):
    p,q=a["p"],a["q"]
    _,valid,good=sc.sampson(mm,p,q)
    g=dict(n=len(p),valid=int(valid.sum()),good=int(good.sum()))
    for i,x in enumerate((p,q)):
        allc,d=sc.grid_count(x,mm["wh"][i])
        gc,_=sc.grid_count(x[good],mm["wh"][i])
        g.update({f"all{i}":allc,f"grid{i}":d,f"good{i}":gc})
    return g,good

def same(a,b):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a)-float(b))<=1e-7

def raw_input(out,m,r,selected):
    if m in MODELS:
        path,blob,h,row=receipt(m,r)
        with np.load(blob,allow_pickle=False) as z:
            a={k:z[k] for k in ("p","q","score")}
        return a,dict(forward=IDS[m],source_blob=h,arch_status=row["solver_status"],arch_rot=row["rotation_error"],arch_trans=row["translation_error"])
    if m=="FUSE":
        sources=[paths(out,k,r) for k in (selected,"S832")]
        aa=[]
        for p,j in sources:
            receipt0=read(j)
            check(sha(p)==receipt0["artifact_sha"],"fusion branch file")
            with np.load(p) as z:
                aa.append({k:z[k] for k in ("p","q","score")})
        return fuse(*aa),dict(forward=digest([selected,"S832","interleave32dual2"]),a_model=selected,
            branch_inputs=[sc.ordered_sha(*[x[k] for k in ("p","q","score")]) for x in aa])
    raw=out/"forward"/m/(pairkey(r)+".npz")
    j=read(raw.with_suffix(".json"))
    check(j["blob_sha"]==sha(raw) and j["pair_id"]==r["pair_id"],"forward receipt")
    return loadnp(raw),j

def valid_cached(p,j,protocol,m,r):
    if not p.is_file() or not j.is_file():
        return None
    state=read(j)
    if state["model"]!=m or state["pair_id"]!=r["pair_id"] or state["protocol"]!=protocol:
        return None
    return state if sha(p)==state["artifact_sha"] else None

def work(args):
    out,m,r,names,protocol,selected=args
    out=Path(out)
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="","replay must be CPU only")
    mm=meta(r);p,j=paths(out,m,r)
    state=valid_cached(p,j,protocol,m,r)
    raw,audit=raw_input(out,m,r,selected)
    native_sha=sc.ordered_sha(raw["p"],raw["q"],raw["score"])
    if state and state["native_sha"]==native_sha and state["audit"]==audit:
        if set(names)<=set(state["completed"]):
            return
        a=loadnp(p)
    else:
        a=raw
        n=len(a["p"])
        check(a["p"].shape==a["q"].shape==(n,2) and a["score"].shape==(n,) and
              np.isfinite(a["p"]).all() and np.isfinite(a["q"]).all(),"invalid match shapes/coordinates")
        a.update(native_index=np.arange(n,dtype=np.int64),native_order=np.arange(n,dtype=np.int32),
            wh=np.array(mm["wh"]),K0=np.array(mm["K0"]),K1=np.array(mm["K1"]),T_0to1=np.array(mm["T_0to1"]))
        g,good=geom(a,mm);a["sampson_pass"]=np.packbits(good)
        state=dict(model=m,scene=mm["scene"],pair_id=r["pair_id"],protocol=protocol,native_sha=native_sha,
                   audit=audit,geometry=g,completed=[],records=[])
    for name in names:
        if name in state["completed"]:
            continue
        solver,ordering,cap=scheme(name)
        for rep in range(5 if name in FIVE else 1):
            start=time.perf_counter()
            ix,seedhex=order_for(name,rep,m,r,a)
            pts,pts1=a["p"][ix],a["q"][ix]
            t=time.perf_counter()
            res,masks=(highsolve if cap==10000 else sc.solve_ordered)(sc.Method(name,solver,ordering,rep),mm,pts,pts1)
            elapsed=time.perf_counter()-t
            if res["reason"] and "OpenCV(" in res["reason"]:
                raise RuntimeError(res["reason"])
            stem=f"{name}_{rep}"
            a[stem+"_indices"]=ix
            for k,v in masks.items():
                if v is not None:
                    a[stem+"_"+k]=np.packbits(sc.unpacked(v).astype(bool).reshape(-1))
            item=dict(model=m,scene=mm["scene"],pair_id=r["pair_id"],direction="0to1",method=name,perm=rep,
              ordering=ordering,solver=solver,maxIters=cap,seed=66,order_seed_hex=seedhex,permutation_sha=fingerprint(ix),
              native_sha=native_sha,ordered_sha=sc.ordered_sha(pts,pts1,a["score"][ix],ix),n=len(ix),
              sort_s=t-start,solve_s=elapsed,archive_npz=str(p.relative_to(out)),mask_prefix=stem,**res)
            if name=="R0" and m in MODELS:
                item.update(archive_status=audit["arch_status"],archive_rotation=audit["arch_rot"],archive_translation=audit["arch_trans"],
                    replay_ok=(audit["arch_status"]==res["status"] and same(res["rotation_deg"],audit["arch_rot"]) and same(res["translation_deg"],audit["arch_trans"])))
            state["records"].append(item)
        state["completed"].append(name)
    npout(p,a)
    state["artifact_sha"]=sha(p)
    dump(j,state)
