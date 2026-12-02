"""Separate native environments return correspondences. The parent owns geometry and pose."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from .protocol import HERE,digest,sha,write,read,receipt,verified,pair_key
from .store import PairStore
from .metrics import evaluate_points,aggregate
from .native import restore_meta

MODELS={"jamma":("JamMa","JamMa-master","jamma.ckpt"),"sure":("SURE","SURE-main","sure_outdoor.ckpt"),
        "loma":("LoMa","LoMa-main","loma-B.pth")}
WEIGHTS={"jamma":("weights/jamma.ckpt","ckpt/jamma.ckpt","checkpoints/jamma.ckpt"),
         "sure":("weights/sure_outdoor.ckpt","weights/sure.ckpt","weights/sure_base.ckpt","ckpt/sure.ckpt","pretrained/sure.ckpt"),
         "loma":("weights/loma-B.pth","weights/LoMa-B.pth","weights/loma-B.pt","checkpoints/loma.pt")}
SOURCE={"jamma":"demo/utlis.py","sure":"src/sure/sure.py","loma":"src/loma/loma.py"}


def resolve(args,root):
    configs={}
    for key,(name,folder,_) in MODELS.items():
        supplied=getattr(args,key+"_dir",None)
        candidates=[root/"external"/name,root/"third_party"/name,root.parent/folder,root.parent/name,root/"baselines"/name]
        repo=Path(supplied).resolve() if supplied else next((x for x in candidates if (x/SOURCE[key]).is_file()),None)
        explicit=getattr(args,key+"_weights",None)
        w=Path(explicit).resolve() if explicit else next((repo/x for x in WEIGHTS[key] if repo and (repo/x).is_file()),None)
        interpreter=Path(getattr(args,key+"_python",None) or sys.executable)
        adapter=getattr(args,key+"_adapter",None)
        hooks=[root/"experiments/phase_b"/(key+"_adapter.py"),root/"external/phase_b"/(key+"_adapter.py")]
        hook=Path(adapter).resolve() if adapter else next((x for x in hooks if x.is_file()),None)
        reason=("explicit --skip-external" if args.skip_external else
                "model repository unavailable" if repo is None or not repo.is_dir() else
                "local checkpoint unavailable" if not w or not w.is_file() else
                "external interpreter unavailable" if not interpreter.is_file() or not os.access(interpreter,os.X_OK) else
                "adapter not found" if hook and not hook.is_file() else None)
        src_hash={}
        if repo and repo.is_dir():
            for directory in ("src","configs","demo"):
                for p in (repo/directory).rglob("*.py"):src_hash[str(p.relative_to(repo))]=sha(p)
        configs[key]=dict(method=name,repo=str(repo) if repo else None,weights=str(w) if w else None,
                python=str(interpreter),adapter=str(hook) if hook else None,adapter_sha=sha(hook) if hook and hook.is_file() else None,
                weights_sha=sha(w) if w and w.is_file() else None,source_sha=digest(src_hash),reason=reason,
                python_sha=sha(interpreter) if interpreter.is_file() else None,candidates=list(map(str,candidates)))
    return configs


def check_output(item,sid):
    if (str(item["scene"]),str(item["pair_id"]))!=sid or item.get("space")!="original_pixel":
        raise ValueError("external pair identity or coordinate convention mismatch")
    p,q=[np.asarray(item[k],float).reshape(-1,2) for k in ("p","q")]
    if len(p)!=len(q) or not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError("invalid external correspondence")
    return p,q


def evaluate(ctx,key):
    name=MODELS[key][0];spec=ctx.external[key]
    rows=ctx.cohorts["tp"];expected=[pair_key(r) for r in rows]
    dest=ctx.out/"external"/key
    ident=digest([ctx.identity,key,spec,expected]);store=PairStore(dest/"pairs",ident)
    dest.mkdir(exist_ok=True,parents=True)
    items=[];failure=None;skip=spec["reason"];missing=[]
    for r in rows:
        seen=store.get("tp",r)
        if seen:items.append(seen["row"])
        else:missing.append(r)
    if not skip and missing:
        task=dest/"request.json";resultdir=dest/"exports";resultdir.mkdir(exist_ok=True)
        work=[dict(scene=s["scene"],pair_id=s["pair_id"],images=[str(ctx.texturepoor_root.joinpath(*Path(s[f"image{i}"]).parts[-4:])) for i in (0,1)],
                   sizes=[s["wh0"],s["wh1"]],file=digest(pair_key(s))) for s in missing]
        write(task,dict(spec=spec,key=key,rows=work,output=str(resultdir),identity=ident))
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1",PYTHONPATH="",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
        worker=spec["adapter"] or str(HERE/"diag/external_worker.py")
        with (dest/"worker.log").open("a") as log:
            proc=subprocess.run([spec["python"],worker,str(task)],env=env,cwd=dest,stdout=log,stderr=subprocess.STDOUT)
        for r in missing:
            path=resultdir/(digest(pair_key(r))+".json")
            if not verified(path,ident):continue
            a=read(path)["payload"]
            try:
                p,q=check_output(a,pair_key(r))
                wh=[r["wh0"],r["wh1"]]
                valid=np.ones(len(p),bool)
                for pts,size in zip((p,q),wh):valid&=((pts>=0)&(pts<np.asarray(size))).all(1)
                meta=restore_meta(dict(scene=r["scene"],pair_id=r["pair_id"],K0=r["K0"],K1=r["K1"],T_0to1=r["T_0to1"],wh=wh))
                val=evaluate_points(meta,p[valid],q[valid])
                val.update(native_matches=len(p),latency_ms=a.get("latency_ms"),peak_gib=a.get("peak_gib"),preprocess=a["preprocess"])
                store.save("tp",r,val);items.append(val)
            except (KeyError,ValueError,OSError) as exc:
                failure=str(exc);break
        details=read(dest/"worker_status.json") if (dest/"worker_status.json").is_file() else {}
        if proc.returncode==78:skip=details.get("reason","missing external dependency")
        elif proc.returncode or len(items)!=len(rows):failure=failure or details.get("reason","adapter did not commit every expected pair")
    summary,scenes=aggregate(items,expected,"tp")
    status="SKIPPED" if skip else "ERROR" if failure or not summary["complete"] else "OK"
    ms=[x["latency_ms"] for x in items if x.get("latency_ms") is not None]
    peak=[x["peak_gib"] for x in items if x.get("peak_gib") is not None]
    row=dict(method=name,status=status,reason=skip or failure,completed=len(items),expected=len(rows),**summary,
             median_ms=float(np.median(ms)) if ms else None,p95_ms=float(np.percentile(ms,95)) if ms else None,infer_reserved_gib=max(peak) if peak else None,
             speed_scope="external model process; per-pair native matcher only; LoMa includes detect/describe",top_n=None)
    write(dest/"summary.json",dict(row=row,scenes=scenes))
    return row
