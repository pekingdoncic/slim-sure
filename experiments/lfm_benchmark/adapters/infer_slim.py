"""Isolated S832 process. Validate the full child request before importing Torch or opening a frame."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server_guard import require_server
ROOT=require_server()

import argparse
import ast
import inspect
import os
import random
import textwrap
import time
import types
from access_policy import Access, HISTORY, PLAN, registered, require_plan
from adapters.base import cache_root, endpoint, gpu_rows, partitions, project
from common import BASE, config, digest, dump, inside, locked, log, read_json, rundir, safe_name, sha

def request(args):
    require_plan(args.plan)
    if args.world_size!=2 or args.rank not in (0,1) or args.model!="s832": raise PermissionError("invalid worker identity")
    out=rundir(args.run_id)
    a=Access()
    spec=read_json(inside(out/"inference_spec.json"))
    binding=read_json(inside(out/"inference_binding.json"))
    if spec["method"]!=config("methods")["methods"]["s832"] or spec["weights_sha"]!=spec["method"]["weights_sha256"]:
        raise PermissionError("unregistered worker checkpoint or method configuration")
    if digest(spec)!=binding["infer_hash"] or binding["manifest"]!=a.manifest["sha256"] or binding["run_id"]!=args.run_id: raise PermissionError("invalid bound inference identity")
    req=read_json(inside(out/f"request_rank{args.rank}.json"))
    expected=partitions(a.manifest["rows"])[args.rank]
    if (req["rows"]!=expected or req["infer_hash"]!=binding["infer_hash"] or req["uuid"]!=os.environ.get("CUDA_VISIBLE_DEVICES")
            or req["world_size"]!=2 or req["rank"]!=args.rank or req["shard_size"]!=binding["shard_size"] or req["shard_size"]<1):
        raise PermissionError("invalid worker scope")
    a.select(req["rows"])
    return a,out,req,spec

def archived_patch(model):
    src=registered(ROOT,"experiments/ccs_slim_tp300_probe/tpmodel.py")
    tree=ast.parse(src.read_text())
    node=next(v for v in tree.body if isinstance(v,ast.FunctionDef) and v.name=="patched_norm")
    def check(valid,msg):
        if not valid: raise ValueError(msg)
    namespace=dict(inspect=inspect,textwrap=textwrap,types=types,check=check,digest=digest,BASE=src.parent)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),"exec"),namespace)
    return namespace["patched_norm"](model)

def load(access,spec):
    import torch
    import cv2
    import triton
    import mamba_ssm
    import numpy as np
    sys.path.insert(0,str(ROOT))
    from configs.cfg_outdoor_test import get_cfg_defaults
    from src.slim import SLiM
    env=spec["environment"]
    for key,mod in (("cv2",cv2),("torch",torch),("triton",triton),("mamba_ssm",mamba_ssm),("numpy",np)):
        if str(mod.__version__)!=env[key]["version"]: raise RuntimeError("worker dependency mismatch "+key)
    if cv2.getBuildInformation()!=env["cv2"]["build"] or torch.version.cuda!=env["torch"]["cuda"] or torch.backends.cudnn.version()!=env["torch"]["cudnn"]:
        raise RuntimeError("incompatible native libraries")
    random.seed(66); np.random.seed(66); torch.manual_seed(66)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.cuda.set_device(0)
    prop=torch.cuda.get_device_properties(0)
    uuid=str(prop.uuid).lower().removeprefix("gpu-")
    if uuid!=os.environ["CUDA_VISIBLE_DEVICES"].lower().removeprefix("gpu-"): raise RuntimeError("physical/logical GPU mismatch")
    cfg=get_cfg_defaults()
    if cfg.MODEL.dump()!=spec["expanded_model_config"]: raise RuntimeError("expanded worker config differs")
    model=SLiM(cfg.MODEL)
    path=registered(access.roots["weights"],spec["method"]["checkpoint"])
    if sha(path)!=spec["weights_sha"]: raise ValueError("checkpoint changed")
    model.load_state_dict(dict(torch.load(path,map_location="cpu",weights_only=False)["state_dict"]),strict=True)
    patch=archived_patch(model)
    if abs(model.coarse_match_thres-.1)>1e-8 or model.refine_iters!=4: raise ValueError("unexpected official configuration")
    return model.eval().cuda(),dict(gpu=str(prop.uuid),gpu_name=prop.name,rru=model.refine_iters,patch=patch,torch=str(torch.__version__),
                                      half="autocast float16",cudnn=torch.backends.cudnn.version(),deterministic=torch.are_deterministic_algorithms_enabled(),
                                      tf32=False,logical_gpu=0,expanded_model_config=cfg.MODEL.dump())

def infer(model,access,row,device,identity,count):
    import cv2
    import numpy as np
    import torch
    from experiments.lowtex_pro5000_hr_aug.data.pad32_adapter import prepare
    from experiments.lowtex_pro5000_hr_aug.evaluation.eval_hr import upload
    from experiments.ccs_slim_v2_diag.diag.native import extract
    from eval_pipelines.cache_io import COORD
    start=time.perf_counter()
    paths=access.images(row)
    import hashlib
    encoded_images=[p.read_bytes() for p in paths]
    if [hashlib.sha256(b).hexdigest() for b in encoded_images]!=identity["image_sha"][row["id"]]:
        raise ValueError("bound image changed")
    images=[cv2.imdecode(np.frombuffer(b,dtype=np.uint8),cv2.IMREAD_GRAYSCALE) for b in encoded_images]
    if any(im is None or list(im.shape[::-1])!=wh for im,wh in zip(images,row["wh"])): raise OSError("image read or dimension mismatch")
    after_read=time.perf_counter()
    inputs,plans=prepare(images,[np.eye(3)]*2,832,valid_1216=1200)
    data=upload(inputs)
    torch.cuda.synchronize()
    after_prepare=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    begin=torch.cuda.Event(enable_timing=True); end=torch.cuda.Event(enable_timing=True)
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
        count()
        begin.record()
        model(data)
        end.record()
        end.synchronize()
        after_model=time.perf_counter()
        raw=extract(data,{"plans":plans})
    ends=[]
    for i,plan in enumerate(plans):
        e=endpoint(row["wh"][i],[plan.rw,plan.rh],[plan.side]*2,padding=(0,0,plan.side-plan.rw,plan.side-plan.rh))
        e.update(camera_ref=row["id"]+"/K"+str(i),image=row["paths"][i],image_sha256=identity["image_sha"][row["id"]][i])
        p=data[f"fine_coord_{i}"].detach().float().cpu().numpy()[raw["live"]]
        original=raw["p" if i==0 else "q"]
        if len(p) and np.max(np.abs(project(p,np.linalg.inv(e["T_original_to_input"]))-original))>1e-3:
            raise ValueError("coordinate mismatch against historical extractor")
        ends.append(e)
    arrays={k:np.asarray(raw[s],dtype=np.int32 if k=="native_idx" else np.float32) for k,s in
            (("mkpts0","p"),("mkpts1","q"),("mconf","score"),("native_idx","live"))}
    n=len(raw["live"]); total=len(data["fine_coord_0"])
    finished=time.perf_counter()
    meta=dict(row=row,ends=ends,status="OK" if n else "EMPTY_MATCH",reason=None,raw_count=total,valid_count=n,removed_count=total-n,
              filter_rule="both endpoints finite and inside network active rectangle; no truncation",coordinate_system=COORD,
              has_conf=True,confidence_definition="higher is better; product of fine row and column FP32 softmax",match_stage="final_refined",
              device=device,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),
              timing_ms=dict(read=(after_read-start)*1000,preprocess=(after_prepare-after_read)*1000,forward=begin.elapsed_time(end),
                             remap=(finished-after_model)*1000,total=(finished-start)*1000))
    return meta,arrays

def run(args):
    a,out,req,spec=request(args)
    from audit import gpu_inventory
    from eval_pipelines.cache_io import array_hash, chunk_rows, commit, receipt_path, resumable_path, verify
    import numpy as np
    ident=req["infer_hash"]; rank=args.rank
    cache=cache_root(ident)
    partdir=inside(cache/"parts"/out.name)
    journal=inside(out/f"worker_rank{rank}.jsonl")
    def event(kind,**data):
        logdir=journal.parent
        import json
        with journal.open("a") as f: f.write(json.dumps(dict(kind=kind,pid=os.getpid(),rank=rank,**data))+"\n")
    with locked(BASE/"work"/("gpu_"+safe_name(req["uuid"])+".lock")):
        parts=[]
        for i,rows in enumerate(chunk_rows(req["rows"],req["shard_size"])):
            p=resumable_path(partdir/f"rank{rank}_part{i:03}.h5",rows,ident,req["environment"])
            if receipt_path(p).exists():
                verify(p,rows,ident,req["environment"])
                event("reuse",ids=[r["id"] for r in rows],sha256=sha(p))
            else: parts.append((p,rows))
        if not parts: return 0
        fresh=next((g for g in gpu_rows(gpu_inventory()) if g["uuid"]==req["uuid"] and g["idle"]),None)
        if not fresh: return 75
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG")!=":4096:8" or Path(sys.executable).resolve()!=Path(spec["python"]):
            raise RuntimeError("worker environment mismatch")
        event("load",uuid=req["uuid"]); model,device=load(a,spec)
        from experiments.ccs_slim_v3.evaluation.kernel_registry import training_kernels
        table=inside(BASE/"work"/out.name/f"rank{rank}"/"kernel_choices.json")
        frozen=registered(ROOT,"experiments/ccs_slim_tp300_probe/runtime/S832_fp16_choices.json")
        saved=read_json(frozen) if spec["kernel_registry"] and sha(frozen)==spec["kernel_registry"] else None
        if saved and saved["runtime"]["gpu"].lower().removeprefix("gpu-")!=device["gpu"].lower().removeprefix("gpu-"): saved=None
        lineage=saved["runtime"]["lineage"] if saved else ident
        from numpy import array_equal
        remaining=sum(len(r) for _,r in parts)
        cache_hits=len(req["rows"])-remaining
        measured=0
        start=time.monotonic()
        with training_kernels(table,lineage,saved):
            first=parts[0][1][0]
            def one(row,purpose):
                event("access",id=row["id"],purpose=purpose)
                try:
                    return infer(model,a,row,device,spec,lambda:event("forward",id=row["id"],purpose=purpose))
                except Exception as exc:
                    event("error",id=row["id"],purpose=purpose,reason=repr(exc))
                    raise
            warm=one(first,"warmup")
            for file,rows in parts:
                values=[]
                for r in rows:
                    value=one(r,"measured"); values.append(value)
                    if r==first:
                        same={k:array_equal(v,warm[1][k]) for k,v in value[1].items()}
                        def point_set(x):
                            a=np.c_[x["mkpts0"],x["mkpts1"],x["mconf"]]
                            return a[np.lexsort(a.T[::-1])]
                        event("repeat",id=r["id"],ordered=same,point_set_equal=array_equal(point_set(value[1]),point_set(warm[1])))
                        if not all(same.values()): raise ValueError("repeat forward differs")
                commit(file,rows,values,ident,req["environment"])
                event("commit",file=str(file),ids=[r["id"] for r in rows],sha256=sha(file))
                remaining-=len(rows)
                measured+=len(rows)
                elapsed=time.monotonic()-start
                eta=remaining*elapsed/measured
                print(f"stage=inference S832 rank={rank} gpu={device['gpu']} completed={cache_hits+measured}/{len(req['rows'])} cache_hits={cache_hits} failures=0 ETA={eta:.1f}s",flush=True)
                if args.fail_after_first_shard: return 86
        event("kernels",file=str(table),sha256=sha(table),device=device)
    return 0

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("plan","model","run-id"): p.add_argument("--"+key,required=True)
    for key in ("rank","world-size"): p.add_argument("--"+key,required=True,type=int)
    p.add_argument("--fail-after-first-shard",action="store_true")
    sys.exit(run(p.parse_args()))
