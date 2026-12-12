"""Cache-only evaluation with a model import sentinel and input/output digests."""
import contextlib
import importlib.abc
import os
import sys
from pathlib import Path
from access_policy import PLAN
from common import BASE, config, digest, dump, inside, read_json, sha, table

class NoModel(importlib.abc.MetaPathFinder):
    def __init__(self): self.attempts=[]
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split(".")[0] in ("torch","triton","mamba_ssm") or fullname.startswith(("src.slim","adapters.infer_slim")):
            self.attempts.append(fullname)
            raise PermissionError("model/compute imports prohibited in offline replay: "+fullname)
        return None

@contextlib.contextmanager
def cpu_only():
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="": raise PermissionError("cache evaluator requires CUDA_VISIBLE_DEVICES empty")
    sentinel=NoModel()
    for name in tuple(sys.modules): sentinel.find_spec(name)
    sys.meta_path.insert(0,sentinel)
    try: yield sentinel
    finally: sys.meta_path.remove(sentinel)

def evaluate(out,access,args):
    with cpu_only() as sentinel:
        from adapters.base import cache_root
        from adapters.import_legacy_cache import camera
        from eval_pipelines.cache_io import verify, array_hash
        from eval_pipelines.eval_tp300 import trials,summarize
        import cv2
        import numpy as np
        rows=access.select(access.manifest["rows"])
        bind=inside(out/"inference_binding.json")
        if not bind.exists(): return 75,dict(status="NO_NEW_FORWARD_CACHE",protocol=args.protocol,forward_calls=0,model_loads=0,import_attempts=sentinel.attempts)
        identity=read_json(bind)
        ih=identity["infer_hash"]
        if (args.infer_hash is not None and args.infer_hash!=ih) or identity["run_id"]!=out.name or identity["model"]!=args.models or identity["manifest"]!=access.manifest["sha256"]:
            raise PermissionError("cache identity mismatch")
        path=cache_root(ih)/"matches.h5"
        before=sha(path)
        payload=verify(path,rows,ih,identity["environment"])
        cams={r["id"]:camera(access,r) for r in rows}
        cam_hash={k:{j:array_hash(v) for j,v in c.items()} for k,c in cams.items()}
        spec=dict(infer_hash=ih,content=before,camera_sha=cam_hash,protocol=args.protocol,options=config("protocols"),opencv=cv2.__version__,
                  build=digest(cv2.getBuildInformation()),numpy=np.__version__,sources={k:sha(inside(BASE/"eval_pipelines"/k)) for k in ("geometry.py","metrics.py","eval_tp300.py","evaluate.py")},
                  order="frozen",failure="infinite pose error / fixed denominator",policy="independent candidate masks, four focal lengths")
        eh=digest(spec); dest=inside(out/"evaluations"/eh)
        items=[]
        for r in rows:
            meta,arr=payload[r["id"]]
            for item in trials(r,arr,cams[r["id"]],args.protocol):
                item.update(raw_count=meta["raw_count"],wh0=r["wh"][0],wh1=r["wh"][1],forward_ms=meta["timing_ms"]["forward"],
                            total_ms=meta["timing_ms"]["total"],peak_allocated=meta["peak_allocated"],peak_reserved=meta["peak_reserved"])
                items.append(item)
        summary=summarize(items,rows)
        if sha(path)!=before: raise ValueError("offline evaluation mutated matches")
        dump(dest/"identity.json",spec)
        dump(dest/"metrics.json",summary)
        table(dest/"solver_trials.csv",items,list(items[0]))
        log=inside(out/"evaluation_index.json")
        index=read_json(log) if log.exists() else {}
        index[args.protocol]=dict(eval_hash=eh,path=str(dest.relative_to(out)),hdf5_sha256=before,forward_calls=0,model_loads=0,import_attempts=sentinel.attempts)
        dump(log,index)
        return 0,index[args.protocol]
