"""Read only the nine pinned, separately addressable archive entries. Original float64 data remains available for replay."""
import sys
from pathlib import Path
if __name__=="__main__":
    sys.dont_write_bytecode=True
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server_guard import require_server
require_server()
import json
import numpy as np
from access_policy import Access, HISTORY, OFFICIAL_SHA, registered
from common import BASE, ROOT, digest, dump, inside, read_json, sha, table

PROTOCOL="a8c9ca41a083001a9ee38ba4ae50af42ed7af3887e9ae39650ea39179c0d2278"
MODELS={"S832":"6bc96e417bdb769c53fb30ed34c9416ea1701dc131c6ee990784b1321acccd31",
        "P16":"b8b643cd09ba8caab5fc1f8adf12c5445ed5859ac3e66b3036196332e1ec4b32",
        "P8":"592700e6b1e7120ac2c6400313f8eae66d4d0c493ddc2c0fbf6b0068716b01c1",
        "F8":"480b9122fd13ce5559104bf9421959875a035c87cd4bd497e53bd6ed96f772e6"}

def legacy(access,row,model):
    access.select([row])
    if model not in MODELS: raise PermissionError(model)
    j=access.old(row,model,".json")
    p=access.old(row,model,".npz")
    meta=read_json(j)
    audit=meta["audit"]
    if (meta["model"],meta["scene"],meta["pair_id"],meta["protocol"])!=(model,row["scene"],row["legacy_id"],PROTOCOL):
        raise ValueError("historical source identity")
    if audit.get("forward_identity",audit.get("forward"))!=MODELS[model] or sha(p)!=meta["artifact_sha"]:
        raise ValueError("historical model/blob identity")
    with np.load(p,allow_pickle=False) as f:
        a={k:f[k] for k in ("p","q","score","native_index","wh","K0","K1","T_0to1")}
    if a["wh"].tolist()!=row["wh"] or a["p"].shape!=a["q"].shape or a["p"].shape!=(len(a["score"]),2):
        raise ValueError("historical dimensions")
    if not np.array_equal(a["native_index"],np.arange(len(a["p"]))) or not all(np.isfinite(v).all() for v in a.values()): raise ValueError("historical order/values")
    return a,meta,p

def camera(access,row):
    access.select([row])
    p=access.old(row,"S832",".npz")
    meta=read_json(access.old(row,"S832",".json"))
    if meta["pair_id"]!=row["legacy_id"] or meta["scene"]!=row["scene"] or meta["protocol"]!=PROTOCOL or meta["artifact_sha"]!=sha(p):
        raise ValueError("unverified camera source")
    with np.load(p,allow_pickle=False) as f:
        return {k:f[k] for k in ("K0","K1","T_0to1","wh")}

def convert(out,access):
    import h5py
    from eval_pipelines.cache_io import array_hash
    results=[]
    folder=inside(out/"legacy")
    folder.mkdir(exist_ok=True)
    for model in MODELS:
        for row in access.manifest["rows"]:
            try:
                a,meta,src=legacy(access,row,model)
                target=inside(folder/(model+"_"+row["id"]+".h5"))
                ident=digest([model,meta["artifact_sha"],"archive-original-v1"])
                if not target.exists():
                    import tempfile,os
                    with tempfile.NamedTemporaryFile(dir=folder,suffix=".partial",delete=False) as t: tmp=t.name
                    try:
                        with h5py.File(tmp,"w") as h:
                            h.attrs.update(schema="lfm-archive-original/1",identity=ident,pair_id=row["id"],direction="0to1",
                                           original_index_provenance="retained-order only; prefilter indices absent",source_sha256=meta["artifact_sha"])
                            for k in ("p","q","score","native_index"): h.create_dataset(k,data=a[k])
                        with h5py.File(tmp,"r") as h:
                            if any(not np.array_equal(h[k][()],a[k]) for k in h): raise ValueError("archive conversion changed data")
                        os.replace(tmp,target)
                    finally: Path(tmp).unlink(missing_ok=True)
                with h5py.File(target,"r") as h:
                    if h.attrs["identity"]!=ident or set(h)!={"p","q","score","native_index"} or any(not np.array_equal(h[k][()],a[k]) for k in h):
                        raise ValueError("invalid prior archive conversion")
                results.append(dict(model=model,id=row["id"],legacy_id=row["legacy_id"],status="REFERENCE_ONLY",source=str(src.relative_to(ROOT)),
                                    source_sha=meta["artifact_sha"],converted=str(target.relative_to(out)),precision=str(a["p"].dtype),valid_count=len(a["p"]),
                                    native_order_sha=array_hash(a["native_index"]),note="过滤前索引/原始总数未归档；允许原精度同序几何回放。"))
            except (OSError,ValueError,KeyError) as exc:
                results.append(dict(model=model,id=row["id"],status="BLOCKED_DEPENDENCY",note=str(exc)))
    table(out/"legacy_conversion.csv",results,["model","id","status","source","source_sha","converted"])
    return results
