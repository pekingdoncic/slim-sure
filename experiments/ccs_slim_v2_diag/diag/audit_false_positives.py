"""Forward 0→1 GT visibility at the projected source. Unknown outputs remain in the oracle."""
import hashlib
import numpy as np
from .metrics import pose,aggregate

LABELS=("inlier","near","mismatch","invisible","unknown")


def classify(p,q,depth0,depth1,k0,k1,t,wh0,wh1,target_scale,rel,absolute):
    p,q=(np.asarray(a,np.float64).reshape(-1,2) for a in (p,q))
    if len(p)!=len(q):raise ValueError("point count mismatch")
    def sample(depth,xy,wh):
        ok=np.isfinite(xy).all(1)&((xy>=0)&(xy<wh)).all(1)
        z=np.full(len(xy),np.nan)
        ids=np.flatnonzero(ok)
        ij=np.floor(xy[ids]).astype(int)
        z[ids]=depth[ij[:,1],ij[:,0]]
        return z,ok
    z,inside=sample(depth0,p,np.asarray(wh0))
    source=inside & np.isfinite(z)&(z>0)
    xyz=(np.c_[p,np.ones(len(p))]@np.linalg.inv(k0).T)*z[:,None]
    moved=xyz@t[:3,:3].T+t[:3,3]
    positive=source&(moved[:,2]>0)
    uvw=moved@k1.T
    uv=np.full((len(p),2),np.nan)
    np.divide(uvw[:,:2],uvw[:,2,None],out=uv,where=positive[:,None])
    surface,inframe=sample(depth1,uv,np.asarray(wh1))
    reliable=positive&inframe&np.isfinite(surface)&(surface>0)
    diff=moved[:,2]-surface
    tol=absolute+surface*rel
    visible=reliable&(np.abs(diff)<=tol)
    behind=source&~positive
    out=positive&~inframe
    occluded=reliable&(diff>tol)
    category=np.full(len(p),4,np.int8)
    reason=np.full(len(p),"source_depth_invalid",dtype="U28")
    reason[positive&inframe&~reliable]="target_depth_missing"
    reason[reliable&(diff < -tol)]="in_front_of_depth"
    for mask,why in ((behind,"behind_camera"),(out,"outside_target"),(occluded,"occluded")):
        category[mask]=3;reason[mask]=why
    epe=np.full(len(p),np.nan)
    epe[visible]=np.linalg.norm((uv[visible]-q[visible])/target_scale,axis=1)
    category[visible]=np.where(epe[visible]<2,0,np.where(epe[visible]<10,1,2))
    reason[visible]="visible"
    return dict(category=category,reason=reason,epe=epe)


def observations(d,meta,model,export,threshold):
    import torch
    from experiments.lowtex_pro5000_hr_aug.data.texture_adapter import energy
    from .native import array
    def arr(key):return array(d[key]).squeeze(0)
    grids,legal=energy(d,"0")
    band=np.where(array(legal),np.where(array(grids)<=threshold,0,1),2)
    ci,cj=export["ci"],export["cj"]
    def centers(ids,w):return np.stack((ids%w,ids//w),axis=1)*8.+4.
    hw0,hw1=d["hw0_c"],d["hw1_c"]; live=export["live"]
    if "keys" in d:
        match=d["i_idx_c"]*int(hw1[0]*hw1[1])+d["j_idx_c"]
        at=torch.searchsorted(d["keys"],match.to(d["keys"].dtype))
        coarse_scores=array(d["logp"][at].float().exp())
    else:
        value=next((d[k] for k in ("coarse_confidence","coarse_match_confidence","coarse_conf") if k in d),None)
        coarse_scores=array(value.float()).reshape(-1) if value is not None else np.full(len(ci),np.nan)
    plans=meta["plans"]
    shared=(arr("depth0"),arr("depth1"),arr("K0"),arr("K1"),arr("T_0to1"),(plans[0].rw,plans[0].rh),(plans[1].rw,plans[1].rh),
            plans[1].scale,model.cfg["depth_relative_tolerance"],model.cfg["depth_absolute_tolerance"])
    outputs={}
    for name,p,q,parent,scores in (("coarse",centers(ci,hw0[1]),centers(cj,hw1[1]),ci,coarse_scores),
                                   ("fine",array(d["fine_coord_0"].float())[live],array(d["fine_coord_1"].float())[live],ci[export["fm"]],export["score"])):
        outputs[name]=dict(**classify(p,q,*shared),band=band[parent],confidence=scores)
    return outputs


def summarize(items):
    output=[]
    for level in ("coarse","fine"):
        z={k:np.concatenate([r[level][k] for r in items]) for k in ("category","band","confidence","reason")}
        for name,band in (("all",None),("LT",0),("Other",1),("unlabelled",2)):
            keep=np.ones(len(z["band"]),bool) if band is None else z["band"]==band
            known=int((keep&(z["category"]<4)).sum());total=int(keep.sum())
            for idx,label in enumerate(LABELS):
                hit=keep&(z["category"]==idx)
                cnt=int(hit.sum());conf=z["confidence"][hit];conf=conf[np.isfinite(conf)]
                qs=np.percentile(conf,[25,50,75]).tolist() if len(conf) else [None]*3
                reasons,counts=np.unique(z["reason"][hit],return_counts=True)
                output.append(dict(level=level,band=name,category=label,count=cnt,known_den=known,all_den=total,
                    pct_known=100*cnt/known if known and idx!=4 else None,pct_all=100*cnt/total if total else None,
                    confidence_mean=float(conf.mean()) if len(conf) else None,confidence_q25=qs[0],confidence_median=qs[1],
                    confidence_q75=qs[2],confidence_n=len(conf),reasons=dict(zip(reasons.tolist(),counts.tolist()))))
    return output


def deletions(category,scene,pair):
    all_ids=np.arange(len(category))
    invisible=np.asarray(category)==3
    count=int(invisible.sum())
    yield "A",None,all_ids
    yield "B",None,all_ids[~invisible]
    for seed in range(5):
        key=hashlib.sha256(f"{seed}/{scene}/{pair}".encode()).digest()
        rng=np.random.default_rng(int.from_bytes(key[:8],"little"))
        remove=rng.choice(len(all_ids),count,replace=False)
        yield "C",seed,np.delete(all_ids,remove)


def oracle_pair(meta,p,q,category):
    rows=[]
    for group,seed,ids in deletions(category,meta["scene"],meta["pair_id"]):
        result=pose(meta,p[ids],q[ids])
        rows.append(dict(result,arm=group,seed=seed,removed=len(p)-len(ids)))
    return rows


def oracle_summary(rows,expected):
    result=[]
    for arm,seed in [("A",None),("B",None),*(("C",s) for s in range(5))]:
        sub=[r for r in rows if r["arm"]==arm and r["seed"]==seed]
        summary,_=aggregate(sub,expected,"md")
        result.append(dict(arm=arm,seed=seed,removed=sum(r["removed"] for r in sub),**summary))
    for metric in ("md_auc5","md_auc10","md_auc20"):
        a,b,*c=[r.get(metric) for r in result]
        if all(v is not None for v in [a,b,*c]) and all(r["complete"] for r in result):
            result[1].update({metric+"_B_minus_A":b-a,metric+"_B_minus_C":b-float(np.mean(c)),
                              metric+"_C_min":min(c),metric+"_C_max":max(c)})
    return result
