"""Metrics in original pixel coordinates. Unsolved pairs have error None."""
from collections import defaultdict
import cv2
import numpy as np


def mean(values):
    values = [x for x in values if x is not None]
    return float(np.mean(values)) if values else None


def ratio(n, d):
    return float(n/d) if d else None


def coverage(points, wh, cell=32):
    p = np.asarray(points).reshape(-1,2)
    w,h = wh
    p = p[((p>=0)&(p<np.array([w,h]))).all(1)]
    return len(np.unique(np.floor(p/cell), axis=0)), int(np.ceil(w/cell)*np.ceil(h/cell))


def sampson(p, q, k0, k1, t, tau_px=1.0):
    p,q = (np.asarray(x,np.float64).reshape(-1,2) for x in (p,q))
    tx,ty,tz=t[:3,3]
    skew=np.array([[0,-tz,ty],[tz,0,-tx],[-ty,tx,0]])
    f=np.linalg.inv(k1).T @ skew @ t[:3,:3] @ np.linalg.inv(k0)
    a,b=(np.c_[x,np.ones(len(x))] for x in (p,q))
    l1,l0=a@f.T,b@f
    den=(l1[:,:2]**2+l0[:,:2]**2).sum(1)
    if np.linalg.norm(f)<1e-15:
        return 0,0,True
    good=den>np.finfo(float).tiny
    passed=good & ((b*l1).sum(1)**2 <= tau_px**2*den)
    return int(passed.sum()),len(p),False


def pose(meta,p,q):
    from utils.metrics import estimate_pose, relative_pose_error
    p,q=(np.asarray(x,np.float64).reshape(-1,2) for x in (p,q))
    if len(p)!=len(q) or not all(np.isfinite(x).all() for x in (p,q)):
        raise ValueError("invalid corresponding points")
    k0,k1,t=(np.asarray(meta[k],np.float64) for k in ("K0","K1","T_0to1"))
    cv2.setRNGSeed(66)
    try:
        result=estimate_pose(p,q,k0,k1,.5,.99999)
    except cv2.error:
        result=None
    status="insufficient_matches" if len(p)<5 else "ransac_failed"
    te=re=None
    if result is not None:
        angles=relative_pose_error(t,*result[:2])
        if np.isfinite(angles).all():
            te,re=map(float,angles)
            status="ok"
        else:
            status="nonfinite_pose"
    return dict(scene_id=str(meta["scene"]),pair_id=str(meta["pair_id"]),n_matches=len(p),
                rotation_error=re,translation_error=te,pose_error=max(re,te) if re is not None else None,solver_status=status)


def evaluate_points(meta,p,q):
    row=pose(meta,p,q)
    n,d,deg=sampson(p,q,*[np.asarray(meta[k],float) for k in ("K0","K1","T_0to1")])
    row.update(epi_n=n,epi_d=d,epi_degenerate=deg,epi=ratio(n,d))
    for i,pts in enumerate((p,q)):
        plan=meta["plans"][i]
        a,b=coverage(pts,(plan.w,plan.h))
        row.update({f"cov{i}_n":a,f"cov{i}_d":b,f"cov{i}":ratio(a,b)})
    return row


def auc(errors):
    from experiments.lowtex_pro5000_hr_aug.evaluation.pose import auc as native
    return native(errors)


def aggregate(rows,expected,domain):
    actual=[(r["scene_id"],r["pair_id"]) for r in rows]
    complete=len(actual)==len(set(actual)) and set(actual)==set(expected) and len(actual)==len(expected)
    if not rows:
        return dict(complete=False,pairs=0),{}
    groups=defaultdict(list)
    for r in rows:
        groups[r["scene_id"]].append(r)
    def group(items):
        z=auc([r["pose_error"] for r in items])
        z.update(pairs=len(items),failed=sum(r["pose_error"] is None for r in items))
        for key in ("epi","cov0","cov1","n_matches"):
            z[key]=mean(r.get(key) for r in items)
        for band in ("lt","other"):
            counts=[r[band] for r in items if band in r]
            if counts:
                z[band+"_recall"]=mean(ratio(c["success"],c["den"]) for c in counts)
                for key,v,d in (("precision","good_children","valid_children"),("epe","epe_sum","valid_children"),("halo","halo_hits","den")):
                    if all(v in c for c in counts):
                        z[band+"_"+key]=ratio(sum(c[v] for c in counts),sum(c[d] for c in counts))
        return z
    scenes={k:group(g) for k,g in groups.items()}
    def macro(k):return mean(x.get(k) for x in scenes.values())
    pooled=auc([r["pose_error"] for r in rows])
    out=dict(complete=complete,pairs=len(rows),failures=sum(r["pose_error"] is None for r in rows),
             zero_matches=sum(r["n_matches"]==0 for r in rows),matches_q=np.percentile([r["n_matches"] for r in rows],[0,25,50,75,100]).tolist())
    for k in (5,10,20):
        out[f"{domain}_auc{k}"]=macro(f"auc@{k}")
        out[f"{domain}_pooled_auc{k}"]=pooled[f"auc@{k}"]
    if domain=="tp":
        out.update({f"tp_{s}_auc10":v["auc@10"] for s,v in scenes.items()})
        out.update(tp_epi_consist=macro("epi"),tp_cov_32px=macro("cov0"),tp_cov1_32px=macro("cov1"),tp_avg_matches=macro("n_matches"),
                   epi_n=sum(r.get("epi_n",0) for r in rows),epi_d=sum(r.get("epi_d",0) for r in rows),
                   epi_valid_pairs=sum(r.get("epi") is not None for r in rows),epi_degenerate_pairs=sum(r.get("epi_degenerate",False) for r in rows))
        out["epi_pooled"]=ratio(out["epi_n"],out["epi_d"])
    else:
        for name,k in (("lt_pct","lt_recall"),("other_pct","other_recall"),("halo_pct","lt_halo"),("lt_precision_pct","lt_precision"),("lt_epe_px","lt_epe")):
            val=macro(k)
            out[name]=None if val is None else val*(1 if name=="lt_epe_px" else 100)
        for band in ("lt","other"):
            out[band+"_den"]=sum(r.get(band,{}).get("den",0) for r in rows)
    return out,scenes
