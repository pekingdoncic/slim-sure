import cv2
import numpy as np
from eval_pipelines.cache_io import view
from eval_pipelines.geometry import homogeneous, pose
from eval_pipelines.metrics import auc

def unified_pair(arrays,camera):
    return pose(arrays["mkpts0"],arrays["mkpts1"],camera,"RANSAC",1000,0)

def homography_transform(H,T0,T1):
    return T1@H@np.linalg.inv(T0)

def projected(p,H):
    h=homogeneous(p)@np.asarray(H).T
    if np.any(np.abs(h[:,2])<1e-12) or not np.isfinite(h).all(): raise ValueError("invalid projective corner")
    return h[:,:2]/h[:,2,None]

def short480(wh):
    w,h=wh
    dims=np.maximum(np.rint(np.array(wh)*480/min(wh)),1)
    sx,sy=dims/np.array(wh)
    return np.array([[sx,0,(sx-1)/2],[0,sy,(sy-1)/2],[0,0,1.]])

def hpatches(arrays,H,wh0,wh1,scale="original"):
    if scale not in ("original","short480"): raise ValueError(scale)
    matches=view(arrays,"top-1000")
    if len(matches["mkpts0"])<4: return dict(status="insufficient_matches",corner_error=None)
    T0,T1=(short480(wh) if scale=="short480" else np.eye(3) for wh in (wh0,wh1))
    p,q=projected(matches["mkpts0"],T0),projected(matches["mkpts1"],T1)
    cv2.setNumThreads(1); cv2.setRNGSeed(0)
    est,_=cv2.findHomography(p,q,cv2.RANSAC,3.0)
    if est is None: return dict(status="solver_failed",corner_error=None)
    w,h=wh0
    corners=projected([[0,0],[w-1,0],[0,h-1],[w-1,h-1]],T0)
    try: err=np.linalg.norm(projected(corners,est)-projected(corners,homography_transform(H,T0,T1)),axis=1).mean()
    except ValueError: return dict(status="invalid_projection",corner_error=None)
    return dict(status="ok",corner_error=float(err),scale=scale)

def hpatches_summary(rows):
    return {group:auc([r["corner_error"] for r in rows if group=="overall" or r["group"]==group],(3,5,10))
            for group in ("illumination","viewpoint","overall") if group=="overall" or any(r["group"]==group for r in rows)}
