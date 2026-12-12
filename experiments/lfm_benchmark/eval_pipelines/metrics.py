import numpy as np
from access_policy import SCENES

def auc(errors,thresholds=(5,10,20)):
    e=np.sort(np.array([np.inf if v is None else v for v in errors],np.float64))
    if not len(e): raise ValueError("empty evaluation cohort")
    if np.any(e<0) or np.isnan(e).any(): raise ValueError("invalid error")
    x=np.r_[0.,e]
    y=np.arange(len(x))/len(e)
    result=[]
    for t in thresholds:
        if t<=0: raise ValueError("invalid AUC threshold")
        j=int(np.searchsorted(x,t,side="left"))
        xs=np.r_[x[:j],t]; ys=np.r_[y[:j],y[j-1]]
        result.append(float(np.sum(np.diff(xs)*(ys[:-1]+ys[1:])*.5)*100/t))
    return result

def aggregate(records,expected):
    if len(expected)!=len({r["id"] for r in expected}): raise ValueError("repeated sample instance")
    trials=sorted({r["trial"] for r in records})
    details=[]
    for trial in trials:
        sub={r["id"]:r for r in records if r["trial"]==trial}
        if set(sub)!={r["id"] for r in expected} or len(sub)!=sum(r["trial"]==trial for r in records):
            raise ValueError("incomplete fixed denominator")
        scores={scene:auc([sub[r["id"]]["pose_deg"] for r in expected if r["scene"]==scene]) for scene in SCENES}
        details.append(dict(trial=trial,by_scene=scores,mean=np.mean(list(scores.values()),axis=0).tolist()))
    if not details: raise ValueError("no trials")
    values=np.array([r["mean"] for r in details])
    return dict(trials=details,mean=values.mean(0).tolist(),sd=values.std(0,ddof=1).tolist() if len(values)>1 else None,
                minimum=values.min(0).tolist(),maximum=values.max(0).tolist(),pairs=len(expected),units="0–100")

def paired_bootstrap(left,right,rows,seed=66,repeats=3000):
    if right is None: return {"status":"NOT_APPLICABLE"}
    ids=[r["id"] for r in rows]
    if len(ids)!=len(set(ids)) or set(left)!=set(ids) or set(right)!=set(ids): raise ValueError("paired IDs do not match")
    a,b=(np.asarray([[np.inf if v is None else v for v in d[k]] for k in ids],float) for d in (left,right))
    if a.shape!=b.shape or a.ndim!=2: raise ValueError("unaligned trials")
    rng=np.random.Generator(np.random.PCG64(seed))
    estimates=np.zeros((repeats,3))
    for scene in SCENES:
        idx=np.array([i for i,r in enumerate(rows) if r["scene"]==scene])
        if not len(idx): raise ValueError("missing scene")
        draws=idx[rng.integers(0,len(idx),size=(repeats,len(idx)))]
        for arm,sign in ((a,1),(b,-1)):
            ordered=np.sort(arm[draws],axis=1)
            # Every strict subthreshold observation contributes its trapezoid and a tail rectangle.
            for j,t in enumerate((5,10,20)):
                mask=ordered<t
                counts=mask.sum(1)
                last=np.where(mask,ordered,0).max(1)
                vals=np.where(mask,ordered,0)
                previous=np.concatenate([np.zeros_like(vals[:,:1,:]),vals[:,:-1,:]],axis=1)
                weights=(np.arange(len(idx))+.5)[None,:,None]/len(idx)
                area=(np.where(mask,vals-previous,0)*weights).sum(1)+(t-last)*counts/len(idx)
                estimates[:,j]+=sign*area.mean(1)*100/t/len(SCENES)
    return dict(status="OK",seed=seed,repeats=repeats,ci95=np.percentile(estimates,[2.5,97.5],axis=0).tolist(),scope="within these three scenes")

def migration(left,right):
    if right is None: return {"status":"NOT_APPLICABLE"}
    if set(left)!=set(right): raise ValueError("pair identities differ")
    changes={}
    for key in left:
        a,b=left[key],right[key]
        changes[key]=dict(before=a,after=b,rescued=a!="双角达标" and b=="双角达标",lost=a=="双角达标" and b!="双角达标")
    return changes
