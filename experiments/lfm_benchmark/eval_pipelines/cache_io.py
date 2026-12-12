"""Transactional original-pixel correspondences. A commit binds HDF5 bytes to its expected cohort."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
import h5py
import numpy as np
from common import digest, dump, encoded, inside, locked, read_json, sha
from access_policy import relative

SCHEMA="lfm-matches/1"
COORD="opencv_original_xy"
FLOATS={"mkpts0","mkpts1","mconf","coarse_kpts0","coarse_kpts1","coarse_conf"}
REQUIRED={"mkpts0","mkpts1","native_idx"}

def array_hash(a):
    import hashlib
    a=np.ascontiguousarray(a)
    h=hashlib.sha256(encoded([a.dtype.str,list(a.shape)]))
    h.update(a.tobytes())
    return h.hexdigest()

def validate(row,meta,arrays):
    paths=list(map(relative,row["paths"]))
    if len(paths)!=2 or digest(paths)!=row["id"] or meta["row"]!=row or row["direction"]!="0to1":
        raise ValueError("pair identity/direction mismatch")
    if set(arrays)-FLOATS-{"native_idx"} or REQUIRED-set(arrays):
        raise ValueError("unknown or missing arrays")
    n=len(arrays["native_idx"])
    raw=meta["raw_count"]
    if not isinstance(raw,int) or raw<n or meta["valid_count"]!=n or meta["removed_count"]!=raw-n:
        raise ValueError("invalid filtering/truncation accounting")
    if meta["status"]!=("OK" if n else "EMPTY_MATCH") or meta["coordinate_system"]!=COORD or not meta["filter_rule"]:
        raise ValueError("invalid state or coordinates")
    if ("mconf" in arrays)!=meta["has_conf"]:
        raise ValueError("confidence presence mismatch")
    if meta["has_conf"] and not meta.get("confidence_definition"):
        raise ValueError("unspecified confidence")
    if not all(isinstance(v,np.ndarray) for v in arrays.values()): raise ValueError("expected numpy arrays")
    for k,a in arrays.items():
        if a.dtype!=np.dtype("int32" if k=="native_idx" else "float32") or not np.isfinite(a).all():
            raise ValueError("invalid dtype or nonfinite array "+k)
        if k.startswith("coarse"): continue
        if a.shape!=((n,2) if k.startswith("mkpts") else (n,)): raise ValueError("invalid shape "+k)
    ix=arrays["native_idx"]
    if len(ix) and (ix[0]<0 or ix[-1]>=raw or np.any(np.diff(ix.astype("int64"))<=0)):
        raise ValueError("invalid prefilter native indices or order")
    coarse={k for k in arrays if k.startswith("coarse")}
    if coarse:
        if not {"coarse_kpts0","coarse_kpts1"}<=coarse or meta.get("coarse_stride",0)<=0 or meta.get("coarse_stage")!="native_coarse":
            raise ValueError("invalid native coarse stage")
        shape=arrays["coarse_kpts0"].shape
        if len(shape)!=2 or shape[1]!=2 or arrays["coarse_kpts1"].shape!=shape or ("coarse_conf" in arrays and arrays["coarse_conf"].shape!=(shape[0],)):
            raise ValueError("coarse shapes")
    if len(meta["ends"])!=2: raise ValueError("two endpoint transforms required")
    for i,end in enumerate(meta["ends"]):
        if end["original_wh"]!=row["wh"][i] or len(end["padding_ltrb"])!=4 or not np.isfinite(end["T_original_to_input"]).all():
            raise ValueError("invalid endpoint metadata")
        T=np.asarray(end["T_original_to_input"],float)
        if T.shape!=(3,3) or abs(np.linalg.det(T))<1e-15: raise ValueError("singular image transform")
        if (len(end["input_wh"])!=2 or min(end["input_wh"])<1 or min(end["original_wh"])<1 or
                len(end["scale_xy"])!=2 or min(end["scale_xy"])<=0 or len(end["crop_xy"])!=2 or
                len(end["valid_xyxy"])!=4 or min(end["padding_ltrb"])<0 or not end["original_center"] or not end["input_center"]):
            raise ValueError("invalid size, scale, crop, padding or pixel center")
        x0,y0,x1,y1=end["valid_xyxy"]
        if not (0<=x0<x1<=end["input_wh"][0] and 0<=y0<y1<=end["input_wh"][1]): raise ValueError("invalid active rectangle")
        width,height=end["original_wh"]
        p=arrays["mkpts"+str(i)]
        if len(p) and (np.any(p < -.5001) or np.any(p > np.array([width,height])-.4999)):
            raise ValueError("original point outside valid pixel support")
    return {k:array_hash(v) for k,v in arrays.items()}

def group_digest(meta,hashes):
    return digest([meta,hashes])

def hard(parent,key):
    if not isinstance(parent.get(key,getlink=True),h5py.HardLink):
        raise PermissionError("external HDF5 link refused")
    item=parent[key]
    if isinstance(item,h5py.Dataset) and (item.is_virtual or item.external):
        raise PermissionError("external HDF5 storage refused")
    return item

def read_file(path,rows,identity,*,compatible=None):
    p=inside(path)
    ids=[r["id"] for r in rows]
    if len(set(ids))!=len(ids): raise ValueError("duplicate pair in shard")
    result={}
    with h5py.File(p,"r") as f:
        if f.attrs["schema"]!=SCHEMA or f.attrs["infer_hash"]!=identity or not f.attrs["complete"]:
            raise ValueError("shard identity/schema/incomplete")
        if compatible is not None and f.attrs["environment"]!=compatible:
            raise ValueError("worker environments differ")
        if json.loads(f.attrs["ordered_ids"])!=ids or set(f.keys())!=set(ids):
            raise ValueError("shard membership/order mismatch")
        for row in rows:
            g=hard(f,row["id"])
            meta=json.loads(g.attrs["meta"])
            if meta["row"]!=row: raise ValueError("unexpected manifest or direction")
            if set(g)-FLOATS-{"native_idx"}: raise ValueError("unknown array")
            arrays={k:hard(g,k)[()] for k in g}
            hashes=validate(row,meta,arrays)
            if group_digest(meta,hashes)!=g.attrs["digest"] or json.loads(g.attrs["array_sha256"])!=hashes or g.attrs["native_order_sha256"]!=hashes["native_idx"]:
                raise ValueError("corrupt pair content")
            result[row["id"]]=(meta,arrays)
    return result

def receipt_path(path):
    return inside(Path(path).with_suffix(".commit.json"))

def verify(path,rows,identity,environment):
    p=inside(path)
    commit=read_json(receipt_path(p))
    if commit["file_sha256"]!=sha(p) or commit["ids"]!=[r["id"] for r in rows] or commit["infer_hash"]!=identity:
        raise ValueError("corrupt or mismatched committed shard")
    return read_file(p,rows,identity,compatible=environment)

def commit(path,rows,records,identity,environment):
    p=inside(path)
    p.parent.mkdir(parents=True,exist_ok=True)
    if len(records)!=len(rows) or len(set(r["id"] for r in rows))!=len(rows): raise ValueError("shard membership")
    with locked(p.with_suffix(".lock")):
        if receipt_path(p).exists():
            existing=verify(p,rows,identity,environment)
            for r,(meta,arrays) in zip(rows,records):
                old_meta,old=existing[r["id"]]
                if old_meta!=meta or {k:array_hash(a) for k,a in arrays.items()}!={k:array_hash(a) for k,a in old.items()}:
                    raise ValueError("committed content is immutable")
            return
        with tempfile.NamedTemporaryFile(dir=p.parent,prefix=p.name+".",suffix=".partial",delete=False) as tmp:
            pending=Path(tmp.name)
        try:
            with h5py.File(pending,"w",track_order=True) as f:
                f.attrs.update(schema=SCHEMA,infer_hash=identity,environment=environment,ordered_ids=json.dumps([r["id"] for r in rows]),complete=False)
                for row,(meta,arrays) in zip(rows,records):
                    hashes=validate(row,meta,arrays)
                    g=f.create_group(row["id"])
                    g.attrs.update(meta=encoded(meta).decode(),array_sha256=encoded(hashes).decode(),native_order_sha256=hashes["native_idx"],digest=group_digest(meta,hashes))
                    for k,v in arrays.items(): g.create_dataset(k,data=v)
                f.attrs["complete"]=True
            read_file(pending,rows,identity,compatible=environment)
            with pending.open("rb") as f: os.fsync(f.fileno())
            os.replace(pending,p)
            dump(receipt_path(p),dict(file=p.name,file_sha256=sha(p),infer_hash=identity,environment=environment,ids=[r["id"] for r in rows]))
        finally:
            pending.unlink(missing_ok=True)

def merge(path,parts,rows,identity,environment,index_only=False):
    p=inside(path)
    mapping={}
    for file,subset in parts:
        data=verify(file,subset,identity,environment)
        for row in subset:
            key=row["id"]
            if key in mapping: raise ValueError("duplicate shard member")
            mapping[key]=(Path(file),row)
    if len(rows)!=len(mapping) or set(mapping)!={r["id"] for r in rows}: raise ValueError("missing or extra pairs in merge")
    index=[dict(id=r["id"],ordinal=r["ordinal"],file=str(mapping[r["id"]][0].relative_to(p.parent)),group=r["id"]) for r in rows]
    if not index_only:
        records={}
        for file,subset in parts: records.update(verify(file,subset,identity,environment))
        commit(p,rows,[records[r["id"]] for r in rows],identity,environment)
        combined=verify(p,rows,identity,environment)
        for k,(meta,arr) in records.items():
            other=combined[k]
            if meta!=other[0] or set(arr)!=set(other[1]) or any(not np.array_equal(v,other[1][name]) for name,v in arr.items()):
                raise ValueError("merge array difference")
    archive=dict(schema=SCHEMA,infer_hash=identity,pairs=index)
    dump(p.with_suffix(".index.json"),archive)
    if p.name=="matches.h5": dump(p.parent/"index.json",archive)
    return index

def reverse(meta,arrays,allow=False):
    if not allow: raise PermissionError("reverse reuse disabled")
    row=dict(meta["row"])
    row["paths"]=row["paths"][::-1]
    row["id"]=digest(row["paths"])
    row["direction"]="1to0"
    row["wh"]=row["wh"][::-1]
    result=dict(meta,row=row,ends=meta["ends"][::-1],reverse_reuse=True)
    for key in ("K","cameras","input_hashes"):
        if key in result: result[key]=result[key][::-1]
    if "T_0to1" in result: result["T_0to1"]=np.linalg.inv(result["T_0to1"]).tolist()
    a=dict(arrays)
    for stem in ("mkpts","coarse_kpts"):
        if stem+"0" in a: a[stem+"0"],a[stem+"1"]=a[stem+"1"],a[stem+"0"]
    return result,a

def view(arrays,order="native",seed=None):
    idx=np.arange(len(arrays["native_idx"]))
    if order in ("score","top-1000","top-10000"):
        if "mconf" not in arrays: raise LookupError("NOT_APPLICABLE: confidence unavailable")
        idx=np.lexsort((arrays["native_idx"],-arrays["mconf"]))
        if order!="score": idx=idx[:int(order.split("-")[1])]
    elif order=="random":
        if seed is None: raise ValueError("random view requires a frozen seed")
        idx=np.random.default_rng(seed).permutation(len(idx))
    elif order=="space":
        from eval_pipelines.geometry import spatial
        idx=spatial(arrays["mkpts0"],arrays.get("mconf"),arrays["native_idx"])
    elif order!="native": raise ValueError(order)
    return {k:v[idx] for k,v in arrays.items() if not k.startswith("coarse")}

def chunk_rows(rows,size=1000,by_scene=False):
    if size<1: raise ValueError("invalid shard size")
    batch=[]
    for row in rows:
        if batch and (len(batch)>=size or (by_scene and row["scene"]!=batch[0]["scene"])):
            yield batch
            batch=[]
        batch.append(row)
    if batch: yield batch

def instances(samples):
    result={}
    for i,sample in enumerate(samples):
        key=digest([relative(x) for x in sample["paths"]])
        result.setdefault(key,[]).append(dict(ordinal=i,bag=sample.get("bag")))
    return result


def indexed_pair(index_path,row,rows,identity,environment):
    index_path=inside(index_path)
    doc=read_json(index_path)
    if doc["schema"]!=SCHEMA or doc["infer_hash"]!=identity or row not in rows:
        raise PermissionError("unbound index or unauthorized pair")
    ids=[r["id"] for r in rows]
    if [v["id"] for v in doc["pairs"]]!=ids or len(set(ids))!=len(rows):
        raise ValueError("index membership mismatch")
    mapping=dict(zip(ids,doc["pairs"]))
    item=mapping[row["id"]]
    file=inside(index_path.parent/relative(item["file"]))
    if file.suffix!=".h5" or not file.is_relative_to(index_path.parent) or item["group"]!=row["id"]:
        raise PermissionError("index redirected")
    sub=[r for r in rows if mapping[r["id"]]["file"]==item["file"]]
    # The receipt owns the complete sealed shard and records its original local order.
    by_id={r["id"]:r for r in sub}
    seal=read_json(receipt_path(file))
    if set(seal["ids"])!=set(by_id): raise ValueError("index differs from committed shard")
    return verify(file,[by_id[k] for k in seal["ids"]],identity,environment)[row["id"]]


def resumable_path(path,rows,identity,environment):
    """Keep a damaged sealed generation for evidence and choose a separate repair name."""
    p=inside(path)
    base=p
    for _ in range(16):
        receipt=receipt_path(p)
        if not receipt.exists(): return p
        try: seal=read_json(receipt)
        except (UnicodeError,ValueError): seal=None
        if seal is not None:
            if seal.get("infer_hash")!=identity or seal.get("environment")!=environment or seal.get("ids")!=[r["id"] for r in rows]:
                raise ValueError("incompatible committed identity")
            try:
                verify(p,rows,identity,environment)
                return p
            except (OSError,ValueError,KeyError): pass
        stamp=digest([p.name,sha(receipt),sha(p) if p.exists() else None])[:20]
        p=inside(base.with_name(base.stem+".repair-"+stamp+base.suffix))
    raise ValueError("too many invalid sealed generations")
