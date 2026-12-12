"""Rank identical correspondences and instrument the repository's exact pose routine."""
import ast
import base64
from dataclasses import asdict, dataclass
from functools import lru_cache
import time
import types

import cv2 as cv
import numpy as np
from scipy.stats import rankdata

from archive import REPO, check, digest, fingerprint

cv.setNumThreads(1)
cv.ocl.setUseOpenCL(False)
SEED=66
ANGLE_TOL=1e-7
AUC_TOL=1e-9
RANDOM_IDS=list(range(5))
NOISE_SEEDS=[701,702,703,704,705]


def native_function(filename,name):
    # Extract only the original numerical function, without importing Torch or the GPU evaluation package.
    path=REPO/filename
    tree=ast.parse(path.read_text())
    node=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name==name)
    env={"np":np,"cv2":cv}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),"exec"),env)
    return env[name]


estimate=native_function("utils/metrics.py","estimate_pose")
angles=native_function("utils/metrics.py","relative_pose_error")
native_auc=native_function("experiments/lowtex_pro5000_hr_aug/evaluation/pose.py","auc")


def packed(a):
    a=np.ascontiguousarray(a)
    return dict(dtype=a.dtype.str,shape=list(a.shape),b64=base64.b64encode(a.tobytes()).decode("ascii"))


def unpacked(x):
    raw=base64.b64decode(x["b64"],validate=True)
    return np.frombuffer(raw,dtype=x["dtype"]).reshape(x["shape"])


def sampson(meta,p,q):
    k0,k1,t=(np.asarray(meta[x],float) for x in ("K0","K1","T_0to1"))
    x,y,z=t[:3,3]
    f=np.linalg.inv(k1).T@np.array([[0,-z,y],[z,0,-x],[-y,x,0]])@t[:3,:3]@np.linalg.inv(k0)
    a,b=(np.c_[v,np.ones(len(v))] for v in (p,q))
    l1,l0=a@f.T,b@f
    den=(l1[:,:2]**2+l0[:,:2]**2).sum(1)
    num=(b*l1).sum(1)**2
    valid=(den>np.finfo(float).tiny)&(np.linalg.norm(f)>=1e-15)
    e=np.full(len(p),np.inf);np.divide(num,den,out=e,where=valid)
    return e,valid,valid&(num<=den)


def grid_count(v,wh):
    inside=((v>=0)&(v<np.asarray(wh))).all(1)
    xy=np.floor(v[inside]/32).astype(np.int64)
    return len(np.unique(xy,axis=0)),int(np.prod(np.ceil(np.array(wh)/32)))


@dataclass(frozen=True)
class Method:
    name:str
    solver:str
    ordering:str
    number:int=0
    fraction:float=1.0


def methods(mode):
    main=[Method("A","RANSAC","native"),Method("B","USAC_PROSAC","random"),Method("C","USAC_PROSAC","score"),Method("D","USAC_PROSAC","gt_sampson")]
    if mode=="quick":return main
    return main+[Method(f"B_p{i}","USAC_PROSAC","random",i) for i in RANDOM_IDS[1:]]+[
        Method(f"rho07_s{i}","USAC_PROSAC","noisy_oracle_rho07",i) for i in NOISE_SEEDS]+[
        Method(f"{tag}_{int(frac*100)}","USAC_PROSAC",order,0,frac) for tag,order in (("C","score"),("D","gt_sampson")) for frac in (.75,.5)]+[
        Method("MAGSAC_C","USAC_MAGSAC","score")]


def noisy(errors,seed,target=.70):
    finite=np.isfinite(errors); a=errors[finite]; n=len(a)
    pred=np.full(len(errors),np.inf)
    info=dict(rho=None,gt_ties=n-len(np.unique(a)),prediction_ties=None,rho_reason=None,noise_sigma_px2=None,rho_valid=n)
    if n<3 or np.ptp(a)==0:
        pred[finite]=a
        info.update(rho_reason="fewer than 3 finite or constant GT",prediction_ties=info["gt_ties"])
        return pred,info
    z=np.random.default_rng(seed).standard_normal(n)
    rx=rankdata(a); rx-=rx.mean()
    def trial(sigma):
        vals=a+sigma*z
        ry=rankdata(vals); ry-=ry.mean()
        return float(np.dot(rx,ry)/(np.linalg.norm(rx)*np.linalg.norm(ry))),vals
    lo,hi=0.,max(float(np.std(a)),1e-14)
    rho,vals=trial(hi)
    for _ in range(30):
        if rho<=target:break
        hi*=2;rho,vals=trial(hi)
    best=(abs(rho-target),rho,hi,vals)
    for _ in range(30):
        mid=(lo+hi)/2; r,v=trial(mid)
        if abs(r-target)<best[0]:best=(abs(r-target),r,mid,v)
        if r>target:lo=mid
        else:hi=mid
    gap,r,sigma,vals=best
    pred[finite]=vals
    info.update(rho=r, prediction_ties=n-len(np.unique(vals)), noise_sigma_px2=sigma,
                rho_reason=None if gap<=.02 else "nearest achieved for this seed/finite rank lattice")
    return pred,info


def rank_inputs(spec,data,a):
    native=a["native_index"]
    seedhex=digest(["prosac-probe-v1",SEED,data["dataset"],data["scene"],data["pair_id"],data["direction"],spec.ordering,spec.number])[:32]
    info=dict(order_seed_hex=None,permutation_number=spec.number)
    extra={}
    if spec.ordering=="native": order=native
    elif spec.ordering=="random":
        info["order_seed_hex"]=seedhex
        order=np.random.default_rng(int(seedhex,16)).permutation(len(native))
    elif spec.ordering=="score":order=np.lexsort((native,-a["score"]))
    else:
        values,valid,_=sampson(data["meta"],a["p"],a["q"])
        if spec.ordering=="noisy_oracle_rho07":
            info["order_seed_hex"]=seedhex
            values,details=noisy(values,int(seedhex,16));info.update(details)
            extra={"predicted_error":packed(values),"prediction_valid":packed(np.isfinite(values))}
        order=np.lexsort((native,values))
    end=int(np.ceil(len(native)*spec.fraction))
    return np.asarray(order[:end],dtype=np.int32),info,extra


def normalized(meta,p,q):
    result=[]
    for pts,field in ((p,"K0"),(q,"K1")):
        k=np.asarray(meta[field],float)
        result.append((pts-k[[0,1],[2,2]][None])/k[[0,1],[0,1]][None])
    return result


def ordered_sha(*values):
    return digest([fingerprint(x) for x in values])


class CapturedCV:
    RANSAC=cv.RANSAC
    def __init__(self,solver):
        self.method=getattr(cv,solver)
        self.est=self.post=self.solver_sha=self.threshold=None
        self.best=0
    def findEssentialMat(self,p,q,camera,*,threshold,prob,method):
        self.solver_sha=ordered_sha(p,q)
        self.threshold=float(threshold)
        e,m=cv.findEssentialMat(p,q,camera,method=self.method,prob=prob,threshold=threshold,maxIters=1000)
        if m is not None:self.est=m.reshape(-1).copy()
        return e,m
    def recoverPose(self,*args,**kwargs):
        result=cv.recoverPose(*args,**kwargs)
        if result[0]>self.best:
            self.best=result[0];self.post=result[3].reshape(-1).copy()
        return result


def solve_ordered(spec,meta,p,q):
    cv.setRNGSeed(SEED)
    cap=CapturedCV(spec.solver)
    # The function's own candidate iteration, mutable mask and best-pose logic are retained.
    call=types.FunctionType(estimate.__code__,dict(estimate.__globals__,cv2=cap))
    reason="insufficient_matches" if len(p)<5 else "ransac_failed"
    detail=None
    try:
        pose=call(p,q,np.asarray(meta["K0"]),np.asarray(meta["K1"]),.5,.99999)
    except cv.error as exc:
        pose=None; detail=str(exc)
    rot=trans=None
    if pose is not None:
        with np.errstate(invalid="ignore",divide="ignore"):
            t,r=angles(np.asarray(meta["T_0to1"]),*pose[:2])
        if np.isfinite([t,r]).all():rot,trans=float(r),float(t);reason="ok"
        else:reason="nonfinite_pose"
    result=dict(rotation_deg=rot,translation_deg=trans,pose_deg=max(rot,trans) if rot is not None else None,
        status=reason,reason=detail if detail else (None if reason=="ok" else reason),success10=rot is not None and max(rot,trans)<=10,
        inliers=None if cap.post is None else int(np.count_nonzero(cap.post)),
        estimate_inliers=None if cap.est is None else int(np.count_nonzero(cap.est)),
        solver_method=int(cap.method),normalized_solver_sha=cap.solver_sha,normalized_threshold=cap.threshold)
    masks={name:packed(value) if value is not None else None for name,value in (("estimate_mask",cap.est),("recover_mask",cap.post))}
    return result,masks


def measurement(spec,data,a):
    t=time.perf_counter()
    ix,info,extra=rank_inputs(spec,data,a)
    sort_s=time.perf_counter()-t
    p,q,score=(a[k][ix] for k in ("p","q","score"))
    t=time.perf_counter(); res,masks=solve_ordered(spec,data["meta"],p,q); solve_s=time.perf_counter()-t
    fields=("dataset","scene","pair_id","direction","model")
    row={k:data[k] for k in fields}
    row.update(method=spec.name,solver=spec.solver,ordering=spec.ordering,seed=SEED,retain=spec.fraction,
        raw_n=len(a["p"]),sent_n=len(ix),sort_s=sort_s,solve_s=solve_s,total_s=sort_s+solve_s,
        native_input_sha=data["input_sha"],ordered_input_sha=ordered_sha(p,q,score,ix),permutation_sha=fingerprint(ix),
        **info,**res)
    if spec.name=="A":
        row.update(archive_rotation=data["archive_r"],archive_translation=data["archive_t"],archive_status=data["archive_status"])
        for new,old,out in (("rotation_deg","archive_rotation","delta_rotation"),("translation_deg","archive_translation","delta_translation")):
            row[out]=None if row[new] is None or row[old] is None else row[new]-row[old]
        row["replay_ok"]=row["status"]==data["archive_status"] and all(
            (row[new] is None and row[old] is None) or (row[delta] is not None and abs(row[delta])<=ANGLE_TOL)
            for new,old,delta in (("rotation_deg","archive_rotation","delta_rotation"),("translation_deg","archive_translation","delta_translation")))
    return dict(row=row,indices=packed(ix),**masks,**extra)
