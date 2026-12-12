"""Stable cross-pair feature dictionaries. Use the installed reader's key function only after inspection."""
from collections import defaultdict
import inspect
from pathlib import Path
import h5py
import numpy as np
from access_policy import relative
from common import digest, inside

def pixels(points):
    xy=np.asarray(points,np.float64)
    if xy.ndim!=2 or xy.shape[1]!=2 or not np.isfinite(xy).all() or np.any(abs(xy)>2**30): raise ValueError("invalid quantization input")
    return np.floor(xy+.5).astype(np.int64)

def convert(pairs):
    points=defaultdict(set)
    checked=[]
    seen=set()
    for source,target,arr in pairs:
        source,target=relative(source),relative(target)
        if source==target or (source,target) in seen: raise ValueError("duplicate or self pair")
        seen.add((source,target))
        p,q=pixels(arr["mkpts0"]),pixels(arr["mkpts1"])
        if p.shape!=q.shape: raise ValueError("endpoint length mismatch")
        for name,coords in ((source,p),(target,q)): points[name].update(map(tuple,coords))
        checked.append((source,target,arr,p,q))
    feats={n:np.array(sorted(cells),np.float32).reshape(-1,2) for n,cells in sorted(points.items())}
    if any(len(x)>np.iinfo(np.int32).max for x in feats.values()): raise OverflowError("feature index exceeds int32")
    lookup={n:{tuple(map(int,xy)):i for i,xy in enumerate(x)} for n,x in feats.items()}
    matches={}; stats={}
    for source,target,arr,p,q in sorted(checked,key=lambda v:(v[0],v[1])):
        src=np.array([lookup[source][tuple(z)] for z in p],np.int64)
        dst=np.array([lookup[target][tuple(z)] for z in q],np.int64)
        scores=arr.get("mconf")
        if scores is not None and (np.shape(scores)!=(len(src),) or not np.isfinite(scores).all()): raise ValueError("invalid scores")
        order=np.lexsort((np.asarray(arr["native_idx"]),dst,src,-scores)) if scores is not None else np.lexsort((np.asarray(arr["native_idx"]),dst,src))
        indices=np.full(len(feats[source]),-1,np.int32)
        conf=np.zeros(len(indices),np.float32) if scores is not None else None
        targets=set()
        for j in order:
            a,b=int(src[j]),int(dst[j])
            if indices[a]!=-1 or b in targets: continue
            indices[a]=b; targets.add(b)
            if conf is not None: conf[a]=scores[j]
        err=[np.linalg.norm(v-arr["mkpts"+str(i)],axis=1) for i,v in enumerate((p,q))]
        stats[source,target]=dict(input=len(p),kept=len(targets),collisions=len(p)-len(targets),retained=len(targets)/len(p) if len(p) else None,
                                  quantization_conflicts=[len(v)-len(np.unique(v,axis=0)) for v in (p,q)],unmatched=int(np.sum(indices<0)),
                                  max_offset=[float(x.max()) if len(x) else None for x in err])
        matches[source,target]=indices,conf
    return feats,matches,stats

def reverse_indices(indices,score,n):
    result=np.full(n,-1,np.int32); conf=None if score is None else np.zeros(n,np.float32)
    for i,j in enumerate(indices):
        if j==-1: continue
        if j<0 or j>=n or result[j]!=-1: raise ValueError("ambiguous reverse index")
        result[j]=i
        if conf is not None: conf[j]=score[i]
    return result,conf

def write_features(folder,method,pairs,key_function=None):
    from common import safe_name
    folder=inside(folder); folder.mkdir(exist_ok=True,parents=True)
    safe_name(method)
    feats,matched,stats=convert(pairs)
    fp,mp=(inside(folder/(prefix+"-"+method+".h5")) for prefix in ("feats","matches"))
    # Without a verified consumer, the bridge's declared key schema is explicitly synthetic.
    key_function=key_function or (lambda a,b:digest([a,b]))
    with h5py.File(fp,"x") as f,h5py.File(mp,"x") as m:
        for name,p in feats.items(): f.create_group(name).create_dataset("keypoints",data=p)
        for (a,b),(arr,score) in matched.items():
            g=m.create_group(relative(key_function(a,b)))
            g.attrs.update(source=a,target=b,pixel_center="opencv integer",quantization="floor(x+0.5)",representative="integer grid center")
            g.create_dataset("matches0",data=arr)
            if score is not None: g.create_dataset("matching_scores0",data=score)
    return fp,mp,stats

def verify_consumer(folder,method,pairs):
    """Probe only the library's file-I/O functions on synthetic files, never its localization pipelines."""
    from importlib.util import find_spec
    if find_spec("hloc") is None: return dict(status="BLOCKED_DEPENDENCY",missing="hloc")
    from hloc.utils import io,parsers
    names=getattr(parsers,"names_to_pair",None)
    reader=getattr(io,"get_matches",None)
    feature_reader=getattr(io,"get_keypoints",None)
    if not all(callable(x) for x in (names,reader,feature_reader)): return dict(status="UNVERIFIED_API")
    a,b,_=pairs[0]
    for fn,args in ((names,(a,b)),(reader,(Path("matches.h5"),a,b)),(feature_reader,(Path("feats.h5"),a))):
        try: inspect.signature(fn).bind(*args)
        except TypeError: return dict(status="UNVERIFIED_API",signature=str(inspect.signature(fn)))
    fp,mp,stats=write_features(folder,method,pairs,names)
    actual=reader(mp,a,b); features=feature_reader(fp,a)
    return dict(status="IO_EXECUTED",consumer_file=inspect.getsourcefile(reader),matches=len(actual[0]),keypoints=len(features))

def registrations():
    return dict(aachen=dict(database_pairs_sha=None,query_pairs_sha=None,retrieval_topk=50,camera_index="reference map required",
                            thresholds=[[.25,2],[.5,5],[5,10]],status="NOT_RUN"),
                inloc=dict(query_pairs_sha=None,retrieval_topk=40,map="database scan 2D-3D to PnP",thresholds=[[.25,10],[.5,10],[1,10]],status="NOT_RUN"))
