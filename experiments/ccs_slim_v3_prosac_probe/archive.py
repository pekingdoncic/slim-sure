"""Read the two registered development manifests and the archived R1216 outputs."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import numpy as np

BASE = Path(__file__).resolve().parent
REPO = Path(subprocess.check_output(["git","-C",str(BASE),"rev-parse","--show-toplevel"],text=True).strip())
DEFAULT_CACHE = REPO/"experiments/ccs_slim_v3/reports/short/v3_short_01"
SHORT_ID = "f56cab802550f77ba34dcb7a3beee946c50d8db53ea425eb306f3776104455ad"
P4 = "ec54385c30f97686dfc32226156ad52eec539008c1279d5ad3d640f122cbe4c8"
MODELS = {
    "P4_K8": ("frozen_routes/K8","K8",P4,"592700e6b1e7120ac2c6400313f8eae66d4d0c493ddc2c0fbf6b0068716b01c1",8),
    "P4_v2": ("eval_baselines_unified/P4_v2/development","P4_v2",P4,"67f93503dfdd1419c8d8ab7c2a1c6d3cf61d56d01838d14d2afedfd77cd89245",16),
    "fixed8": ("groups/fixed8/R1216/dev","fixed8","f6e523a6748fe7c0fe92bc18748b1c20162fe9469005af289203abd6a3560352","44a3a2abe8056081077d53580fbb154789625926ebfb7f9662ba6352b7178fcd",8),
}
SCORE = "native.confidence: FP32 row-softmax(i→j) × column-softmax(j→i) of sim_matrix_f at (m_idx_it,i_idx_it,j_idx_it), after matched_original live filtering"
MANIFESTS={"md":"megadepth_dev_pairs","tp":"texturepoor_val_pairs"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def compact(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":"))


def digest(obj):
    return hashlib.sha256(compact(obj).encode()).hexdigest()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    return h.hexdigest()


def fingerprint(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str((a.dtype,a.shape)).encode()+a.tobytes()).hexdigest()


def check(ok,message):
    if not ok: raise ValueError(message)


def write(path,obj):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def make_plan(cohorts,mode):
    groups=defaultdict(list)
    for dom,rows in cohorts.items():
        for ordinal,r in enumerate(rows):
            groups[dom,str(r["scene"])].append(dict(dataset=dom,scene=str(r["scene"]),pair_id=str(r["pair_id"]),
                direction=r.get("direction","0to1"),manifest_ordinal=ordinal))
    lanes=[]
    for (dom,scene),rows in sorted(groups.items(),key=lambda k:(k[0][0]!="tp",k[0][1])):
        n=len(rows) if mode=="full" else min(len(rows),10 if dom=="tp" else 2)
        # Inclusive endpoints, round-half-up in original manifest order.
        indices=[(2*i*(len(rows)-1)+n-1)//(2*(n-1)) if n>1 else 0 for i in range(n)]
        lanes.append([rows[i] for i in indices])
    return [r for stripe in itertools.zip_longest(*lanes) for r in stripe if r is not None]


def registry(cache):
    run,ident=read(cache/"run.json"),read(cache/"identity.json")
    check(run["run_id"]=="v3_short_01" and run["phase"]=="COMPLETE" and run["identity"]==ident["identity"]==SHORT_ID,"Short identity")
    b=ident["details"]["base"]
    check(b["forward"]["rru_p4"]==2 and b["checkpoint"]["p4_v2"]==P4,"P4 weights/RRU")
    check(sha(REPO/"utils/metrics.py")==b["solver"],"native solver changed")
    folder=REPO/"experiments/lowtex_pro5000_hr_aug/manifests"
    cohorts={}
    for dom,name in MANIFESTS.items():
        f=folder/(name+".json")
        check(sha(f)==b["manifest"][dom],"Dev manifest hash")
        rows=read(f)
        keys=[[str(x["scene"]),str(x["pair_id"])] for x in rows]
        counts=Counter(k[0] for k in keys)
        check(keys==b["samples"][dom] and len(set(map(tuple,keys)))==len(keys),"Dev identity/order")
        check(len(counts)==(8 if dom=="md" else 3) and set(counts.values())==({32} if dom=="md" else {100}),"Dev scene counts")
        if dom=="tp":check(set(counts)=={"1012","1026","1029"},"TP Dev scenes")
        cohorts[dom]=rows
    return b,cohorts


def model_record(cache,model):
    rel,label,weight,ident,k=MODELS[model]
    result=read(cache/rel/"eval.json")
    check((result["identity"],result["scope"],result["side"],result["label"])==(ident,"full",1216,label),"model cache signature")
    cover=read(cache/rel/"pair_coverage.json")
    check(cover["identity"]==ident and cover["status"]=="complete" and cover["expected"]==556,"coverage identity")
    if model=="fixed8":
        st=read(cache/"groups/fixed8/R1216/stage.json")["result"]
        check(st["checkpoint"]["sha256"]==weight and st["dev"]==ident,"trained checkpoint")
    return dict(model=model,weight_sha256=weight,eval_identity=ident,rru=2,K=k,side=1216,source=rel,
        complete_dev={d:result["result"][d][d+"_auc10"] for d in MANIFESTS})


@lru_cache(maxsize=2048)
def prefilter_gap(n,target):
    """Return only a reconstruction whose entire typed array matches the frozen SHA."""
    for missing in (1,2,3):
        candidate=np.arange(missing,n+missing,dtype=np.int64)
        for gap in range(n):
            if fingerprint(candidate)==target:return gap,missing
            candidate[gap]=gap
    return None


def load_pair(cache,model,item,manifest):
    dom,scene,key,direction=(item[k] for k in ("dataset","scene","pair_id","direction"))
    uid=digest([dom,scene,key,direction])
    rel,label,weight,ident,k=MODELS[model]
    path=cache/rel/"pairs"/(uid+".json")
    info=read(path); payload=info["payload"]; row=payload["row"]; meta=row["meta"]
    check(info["identity"]==ident and info["digest"]==digest(payload),"pair receipt digest")
    check((scene,key,direction,1216)==(row["scene_id"],row["pair_id"],row["direction"],row["resolution"]) and direction=="0to1","pair key/direction/R1216")
    frames=[str(manifest.get("image"+str(i),manifest.get("frame"+str(i)))) for i in range(2)]
    check((meta["scene"],meta["pair_id"])==(scene,key) and frames==row["frames"],"frame direction")
    if dom=="tp":
        for field in ("K0","K1","T_0to1"):check(np.array_equal(meta[field],manifest[field]),"manifest "+field)
        check(meta["wh"]==[manifest["wh0"],manifest["wh1"]],"manifest image dimensions")
    else:
        other="P4_v2" if model=="P4_K8" else "P4_K8"
        ref=read(cache/MODELS[other][0]/"pairs"/path.name)
        check(ref["identity"]==MODELS[other][3] and ref["digest"]==digest(ref["payload"]) and ref["payload"]["row"]["meta"]==meta,"independent archived MD geometry")
    for field,shape in (("K0",(3,3)),("K1",(3,3)),("T_0to1",(4,4))):
        v=np.array(meta[field]);check(v.shape==shape and np.isfinite(v).all(),field)
    check(all(min(wh)>0 for wh in meta["wh"]) and all(np.linalg.det(meta[n])>0 for n in ("K0","K1")),"camera valid domain")
    tf=np.array(meta["T_0to1"])
    check(np.allclose(tf[3],[0,0,0,1]) and np.allclose(tf[:3,:3]@tf[:3,:3].T,np.eye(3),atol=2e-4),"GT transform")
    blob=path.with_suffix(".npz")
    check(sha(blob)==payload["files"][blob.name],"NPZ hash")
    with np.load(blob,allow_pickle=False) as z:
        fields=sorted(z.files); arrays={n:z[n] for n in ("p","q","score")}
    n=row["n_matches"]
    for name,v in arrays.items():
        check(v.shape==((n,) if name=="score" else (n,2)) and np.isfinite(v).all() and fingerprint(v)==row["matches_hash"][name],"cache "+name)
    native=np.arange(n,dtype=np.int64);inside=np.ones(n,dtype=bool)
    for i,v in enumerate((arrays["p"],arrays["q"])):
        inside &= ((v>=0)&(v<np.array(meta["wh"][i]))).all(axis=1)
    arrays.update(native_index=native,original_domain_valid=inside)
    live_hash=row["matches_hash"].get("live")
    live_status="pre-filter IDs hash only; native_index is the exact archived solver row ordinal"
    if fingerprint(native)==live_hash:
        live_status="pre-filter live IDs verified identical to native_index by archive hash"
        arrays["pre_filter_live"]=native.copy()
    elif live_hash:
        gap=prefilter_gap(n,live_hash)
        if gap is not None:
            recovered=native.copy();recovered[gap[0]:]+=gap[1]
            check(fingerprint(recovered)==live_hash,"pre-filter ID reconstruction")
            arrays["pre_filter_live"]=recovered
            live_status="pre-filter live IDs recovered exactly and verified by archive hash"
    data=dict(item,model=model,uid=uid,meta=meta,frames=frames,archive_receipt=sha(path),archive_blob=payload["files"][blob.name],
        archive_status=row["solver_status"],archive_r=row["rotation_error"],archive_t=row["translation_error"],
        archive_epi=row["epi_n"],archive_epi_den=row["epi_d"],score_source=SCORE,archive_fields=fields,
        native_index_definition="zero-based NPZ p/q/score row, native classic order, duplicates retained",
        live_id_status=live_status,live_id_sha=live_hash,inside_original_rect=int(inside.sum()))
    return data,arrays
