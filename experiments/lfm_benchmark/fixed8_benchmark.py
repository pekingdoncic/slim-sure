#!/usr/bin/env python3
"""Run a positively registered fixed8 checkpoint on frozen benchmark image pairs."""
import argparse
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode=True
from server_guard import require_server
ROOT=require_server()
from common import BASE,digest,dump,inside,locked,read_json,rundir,safe_name,sandbox_env,sha,table
from adapters.fixed8_formal import Worker,configuration,guard_gpu
from eval_pipelines.fixed8_inputs import freeze
from eval_pipelines import cache_io
from eval_pipelines.eval_pose_ocv import unified_pair,hpatches,hpatches_summary
from eval_pipelines.metrics import auc

def parts(rows,size=20):
    for start in range(0,len(rows),size):yield rows[start:start+size]

def active(archive):
    return [r for r in archive["rows"] if not any(n in archive["input_errors"] for n in r["paths"])]

def path_from(out,domain,spec):
    method=spec.get("inference",{}).get("model",{}).get("cache_model", "fixed8_r1216_step8000")
    if method not in ("fixed8_r1216_step8000", "sure_release", "slim_default"):
        raise ValueError("unknown cache method")
    p=inside(BASE/"cache_matches"/domain/"test"/method/spec["infer_hash"])
    return p

def score(out,domain):
    archive=read_json(out/(domain+"_inputs.json"))
    binding=read_json(out/(domain+"_binding.json"))
    if digest(archive)!=binding["input_digest"]: raise ValueError("registered inputs do not match")
    p=path_from(out,domain,binding); records={}
    for i,chunk in enumerate(parts(active(archive))):
        raw=cache_io.verify(p/f"part_{i:04d}.h5",chunk,binding["infer_hash"],binding["environment_hash"])
        for r in chunk:
            meta,arr=raw[r["id"]]; geo=archive["geometry"][r["id"]]
            x=dict(ordinal=r["ordinal"],id=r["id"],scene=r["scene"],label=r["label"],image0=r["paths"][0],image1=r["paths"][1],input_status="OK",matches=meta["valid_count"],raw_count=meta["raw_count"],model_gpu_seconds=meta["gpu_forward_seconds"])
            if domain in ("md","sn"):
                x.update(unified_pair(arr,geo))
            else:
                x["group"]=geo["group"]
                for scale in ("original","short480"):
                    v=hpatches(arr,geo["H"],*r["wh"],scale=scale)
                    x[scale+"_error_px"]=v["corner_error"];x[scale+"_status"]=v["status"]
            records[r["id"]]=x
    for r in archive["rows"]:
        if r["id"] in records:continue
        missing=[n for n in r["paths"] if n in archive["input_errors"]]
        if not missing or domain!="hp":raise ValueError("incomplete forward coverage")
        records[r["id"]]=dict(ordinal=r["ordinal"],id=r["id"],scene=r["scene"],label=r["label"],image0=r["paths"][0],image1=r["paths"][1],group=archive["geometry"][r["id"]]["group"],input_status="CORRUPT_INPUT",reason=archive["input_errors"][missing[0]],original_error_px=None,short480_error_px=None,original_status="CORRUPT_INPUT",short480_status="CORRUPT_INPUT")
    rows=[records[r["id"]] for r in archive["rows"]]
    good=[r for r in rows if r["input_status"]=="OK"]
    res=dict(dataset=domain,model="CCS-SLiM v3 fixed8 R1216 step 8000",cohort=len(rows),input_ok=len(good),input_failures=len(rows)-len(good),status="COMPLETE" if len(rows)==len(good) else "PARTIAL_INPUT",inference_hash=binding["infer_hash"],score_model_forward_count=0,matches=sum(r["matches"] for r in good),gpu_model_seconds=sum(r["model_gpu_seconds"] for r in good),eval_source_sha={n:sha(BASE/"eval_pipelines"/n) for n in ("eval_pose_ocv.py","geometry.py","metrics.py","cache_io.py")})
    if domain in ("md","sn"):
        res.update(auc_deg=[5,10,20],auc_pct=auc([r["pose_deg"] for r in rows],(5,10,20)),solved=sum(r["status"]=="ok" for r in rows))
    else:
        res["auc_threshold_px"]=[3,5,10]
        for scale in ("original","short480"):
            def sub(cohort):return hpatches_summary([dict(group=r["group"],corner_error=r[scale+"_error_px"]) for r in cohort])
            res[scale]=dict(full_denominator_auc_pct=sub(rows),available_only_auc_pct=sub(good),solved=sum(r[scale+"_status"]=="ok" for r in rows))
    table(out/(domain+"_pairs.csv"),rows,["ordinal","id","scene","label","image0","image1","input_status","matches"])
    dump(out/(domain+"_metrics.json"),res);print(res,flush=True)

def run(out,domain,req,archive,*,resolver=None,checkpoint_after_pairs=None,loader=None):
    if loader is None:
        spec=configuration(req); model=Worker(req,spec)
    else:
        spec,model=loader(req,domain,archive)
    envhash=digest(model.environment)
    inference=dict(model=spec,environment=model.environment,precision=model.precision,input_identity=digest(dict(rows=archive["rows"],images=archive["images"])),dataset=domain)
    bind=dict(infer_hash=digest(inference),environment_hash=envhash,input_digest=digest(archive),inference=inference)
    bf=out/(domain+"_binding.json")
    if bf.exists() and read_json(bf)!=bind:raise ValueError("run identity changed")
    dump(bf,bind)
    folder=path_from(out,domain,bind);rows=active(archive);done=fresh=reused=0;shards=[];start=time.monotonic()
    previous_file=out/(domain+"_progress.json")
    previous=read_json(previous_file).get("done",0) if previous_file.exists() else 0
    import torch
    for i,chunk in enumerate(parts(rows)):
        guard_gpu(req)
        file=folder/f"part_{i:04d}.h5";shards.append((file,chunk))
        if cache_io.receipt_path(file).exists():
            cache_io.verify(file,chunk,bind["infer_hash"],envhash);reused+=len(chunk)
        else:
            records=[]
            for row in chunk:
                try:
                    record=model.forward(domain,row) if resolver is None else model.forward(domain,row,resolve=resolver)
                    records.append(record)
                except Exception:
                    print(f"forward failed ordinal={row['ordinal']} pair={row['id']} images={row['paths']}",flush=True);raise
            cache_io.commit(file,chunk,records,bind["infer_hash"],envhash);fresh+=len(chunk)
        done+=len(chunk)
        prog=dict(dataset=domain,state="running",done=done,eligible=len(rows),cohort=len(archive["rows"]),fresh=fresh,reused=reused,elapsed_seconds=time.monotonic()-start,peak_vram_gib=torch.cuda.max_memory_reserved()/2**30)
        if done>=previous:
            dump(out/(domain+"_progress.json"),prog)
        print(f"{domain} {done}/{len(rows)} cached={reused} gpu_reserved_peak_GiB={prog['peak_vram_gib']:.2f} elapsed={prog['elapsed_seconds']:.1f}s",flush=True)
        if checkpoint_after_pairs is not None and fresh>=checkpoint_after_pairs and done<len(rows):
            return
    cache_io.merge(folder/"matches.h5",shards,rows,bind["infer_hash"],envhash,index_only=True)
    prog["state"]="cache_complete";dump(out/(domain+"_progress.json"),prog)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--run-id",required=True,type=safe_name);parser.add_argument("--domain",choices=["md","hp","sn"],required=True);parser.add_argument("--phase",choices=["prepare","run","score"],required=True)
    a=parser.parse_args();out=rundir(a.run_id)
    req=read_json(out/"request.json")
    if req.get("run")!=a.run_id or a.domain not in req.get("datasets",[]) or not req.get("formal_test_requested_by_user") or not req.get("user_confirmed_named_development_checkpoint"):raise PermissionError("missing fixed8 formal registration")
    env=sandbox_env(BASE/"work"/a.run_id/"runtime")
    if a.phase=="run":env["CUDA_VISIBLE_DEVICES"]=req["shared_gpu_exception"]["device"]
    os.environ.update(env)
    with locked(out/(a.domain+"_"+a.phase+".lock")):
        if a.phase=="score": score(out,a.domain);return
        archive=freeze(out,a.domain)
        if a.phase=="prepare":
            print(a.domain,len(archive["rows"]),len(active(archive)),flush=True);return
        run(out,a.domain,req,archive)
if __name__=="__main__":main()
