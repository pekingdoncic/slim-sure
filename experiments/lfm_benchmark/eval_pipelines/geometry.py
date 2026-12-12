"""Original-pixel epipolar geometry and GT-independent point order."""
from collections import defaultdict
from itertools import zip_longest
import cv2
import numpy as np
from common import digest

def homogeneous(p):
    p=np.asarray(p,np.float64).reshape(-1,2)
    return np.c_[p,np.ones(len(p))]

def normalize(p,K):
    rays=homogeneous(p)@np.linalg.inv(np.asarray(K,np.float64)).T
    return rays[:,:2]/rays[:,2:3]

def threshold_norm(k0,k1,pixels=.5):
    focal=np.asarray([k0[0,0],k0[1,1],k1[0,0],k1[1,1]])
    if np.any(focal<=0) or not np.isfinite(focal).all(): raise ValueError("invalid focal lengths")
    return float(pixels/np.mean(focal))

def recover(E,p,q,mask,fn=None):
    if E is None or mask is None: return None
    matrix=np.asarray(E)
    if matrix.ndim!=2 or matrix.shape[1]!=3 or matrix.shape[0]%3: return None
    fn=fn or cv2.recoverPose
    best=None
    for i,e in enumerate(matrix.reshape(-1,3,3)):
        if not np.isfinite(e).all(): continue
        result=fn(e,p,q,np.eye(3),distanceThresh=1e9,mask=mask.copy())
        n,R,t,valid=result[:4]
        if n>0 and (best is None or n>best[0]):
            best=(int(n),R,np.asarray(t).reshape(3),i)
    return best

def angles(R,t,T):
    T=np.asarray(T,np.float64)
    gt=T[:3,3]
    norm=np.linalg.norm(gt)*np.linalg.norm(t)
    if not np.isfinite(norm) or norm<=1e-15: return None
    r=np.degrees(np.arccos(np.clip((np.trace(R.T@T[:3,:3])-1)/2,-1,1)))
    a=np.degrees(np.arccos(np.clip(abs(np.dot(t,gt)/norm),0,1)))
    return float(r),float(a)

def pose(p,q,cam,backend="RANSAC",cap=1000,seed=0):
    if not hasattr(cv2,backend): raise RuntimeError("BLOCKED_DEPENDENCY: OpenCV "+backend)
    cv2.setNumThreads(1); cv2.ocl.setUseOpenCL(False); cv2.setRNGSeed(seed); np.random.seed(seed)
    k0,k1=(np.asarray(cam[k],np.float64) for k in ("K0","K1"))
    threshold=threshold_norm(k0,k1)
    result=dict(status="insufficient_matches",rotation_deg=None,translation_deg=None,pose_deg=None,inliers=0,
                seed=seed,backend=backend,opencv=cv2.__version__,threshold_norm=threshold,max_iters=cap,prob=.99999)
    if len(p)<5: return result
    x,y=normalize(p,k0),normalize(q,k1)
    E,mask=cv2.findEssentialMat(x,y,np.eye(3),method=getattr(cv2,backend),prob=.99999,threshold=threshold,maxIters=cap)
    best=recover(E,x,y,mask)
    if best is None:
        result["status"]="ransac_failed"
        return result
    n,R,t,i=best
    errs=angles(R,t,cam["T_0to1"])
    if errs is None: result["status"]="degenerate_pose"
    else: result.update(status="ok",rotation_deg=errs[0],translation_deg=errs[1],pose_deg=max(errs),inliers=n,E_candidate=i)
    return result

def sampson(p,q,cam):
    k0,k1,T=(np.asarray(cam[k],np.float64) for k in ("K0","K1","T_0to1"))
    tx,ty,tz=T[:3,3]
    cross=np.array([[0,-tz,ty],[tz,0,-tx],[-ty,tx,0]])
    F=np.linalg.inv(k1).T@cross@T[:3,:3]@np.linalg.inv(k0)
    a,b=homogeneous(p),homogeneous(q)
    l1,l0=a@F.T,b@F
    den=(l1[:,:2]**2+l0[:,:2]**2).sum(axis=1)
    num=(b*l1).sum(axis=1)**2
    valid=np.isfinite(num)&np.isfinite(den)&(den>np.finfo(float).tiny)&(np.linalg.norm(F)>=1e-15)
    return valid,valid&(num<=den)

def grid(p,wh):
    p=np.asarray(p)
    inside=((p>=0)&(p<np.asarray(wh))).all(axis=1)
    cells=np.floor(p[inside]/32).astype(np.int64)
    return len(np.unique(cells,axis=0)),int(np.prod(np.ceil(np.asarray(wh)/32)))

def diagnostics(p,q,cam):
    valid,good=sampson(p,q,cam)
    result=dict(matches=len(p),sampson_good=int(good.sum()),sampson_valid=int(valid.sum()),sampson_degenerate=int((~valid).sum()))
    for i,arr in enumerate((p,q)):
        count,total=grid(arr[good],cam["wh"][i])
        result.update({f"grid{i}_good":count,f"grid{i}_total":total,f"coverage{i}":count/total})
    return result

def spatial(p,score=None,native=None):
    n=len(p); native=np.arange(n) if native is None else native
    order=np.argsort(native,kind="stable") if score is None else np.lexsort((native,-np.asarray(score,dtype=float)))
    groups=defaultdict(list)
    cells=np.floor(p/32).astype(np.int64)
    for i in order:
        x,y=cells[i]; groups[(y,x)].append(i)
    return np.array([i for turn in zip_longest(*(groups[k] for k in sorted(groups))) for i in turn if i is not None],np.int32)

def order_for(protocol,trial,row,p,score,native):
    if protocol in ("r5","u5"):
        hexseed=digest(["prosac-probe-v1",66,"tp",row["scene"],row["legacy_id"],"0to1","random",trial])[:32]
        return np.random.default_rng(int(hexseed,16)).permutation(len(p)).astype(np.int32),hexseed
    if protocol=="m10k_space": return spatial(p,score,native),None
    if protocol=="u_score":
        if score is None: raise LookupError("NOT_APPLICABLE: no confidence")
        return np.lexsort((native,-score)).astype(np.int32),None
    if protocol not in ("r0","u0"): raise ValueError(protocol)
    return np.arange(len(p),dtype=np.int32),None

def category(n,rotation,translation):
    if n<5: return "少于5点"
    if rotation is None or translation is None: return "求解失败"
    return { (True,True):"双超",(True,False):"仅旋转超标",(False,True):"仅平移超标",(False,False):"双角达标"}[rotation>10,translation>10]
