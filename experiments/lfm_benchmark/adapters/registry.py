import concurrent.futures
import json
import os
import subprocess
import time
from pathlib import Path
from access_policy import PLAN
from adapters.base import cache_root, gpu_rows, inference_spec, interpreter, partitions
from audit import gpu_inventory
from common import BASE, digest, dump, inside, locked, log, read_json, sandbox_env, sha
from eval_pipelines.cache_io import chunk_rows, merge, receipt_path, resumable_path, verify

def events(out,rank):
    p=inside(out/f"worker_rank{rank}.jsonl")
    return [json.loads(line) for line in p.read_text().splitlines()] if p.exists() else []

def worker(out,access,request,controlled):
    rank=request["rank"]
    dump(out/f"request_rank{rank}.json",request)
    work=inside(BASE/"work"/out.name/f"rank{rank}")
    env=sandbox_env(work)
    env["CUDA_VISIBLE_DEVICES"]=request["uuid"]
    cmd=interpreter(access.local,"s832",BASE/"adapters/infer_slim.py")+["--plan",PLAN,"--model","s832","--run-id",out.name,"--rank",str(rank),"--world-size","2"]
    if controlled: cmd.append("--fail-after-first-shard")
    logpath=inside(out/f"child_rank{rank}.log")
    start=time.monotonic()
    with logpath.open("a+") as output:
        proc=subprocess.run(cmd,cwd=work,env=env,stdout=output,stderr=subprocess.STDOUT)
        output.seek(0)
        summary=output.read()[-1200:] if proc.returncode else ""
    log(out,"worker_exit",argv=cmd,rank=rank,uuid=request["uuid"],rc=proc.returncode,elapsed_s=time.monotonic()-start,error_summary=summary)
    return proc.returncode

def run(out,access,args):
    if not 1<=args.shard_size<=2000: raise ValueError("shard size outside supported interval")
    rows=access.select(access.manifest["rows"])
    info=gpu_inventory()
    devices=gpu_rows(info)
    visibility=os.environ.get("CUDA_VISIBLE_DEVICES")
    if visibility is not None:
        allowed={s.strip() for s in visibility.split(",") if s.strip()}
        devices=[g for g in devices if str(g["index"]) in allowed or g["uuid"] in allowed]
    timing=time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())
    dump(out/("gpu_"+timing+".json"),info)
    if args.cache_only:
        link=inside(out/"inference_binding.json")
        if not link.is_file(): return 75,dict(status="PENDING_SERVER_GPU",reason="no bound run cache",forward_calls=0)
        bind=read_json(link)
        if bind["manifest"]!=access.manifest["sha256"] or bind["run_id"]!=out.name: raise ValueError("cache binding mismatch")
        verify(cache_root(bind["infer_hash"])/"matches.h5",rows,bind["infer_hash"],bind["environment"])
        return 0,dict(status="CACHE_VERIFIED",forward_calls=0,reused=len(rows))
    if args.gpus in ("none","auto"):
        selected=[g for g in devices if g["idle"]][:2] if args.gpus=="auto" else []
    else:
        requested=[int(i) for i in args.gpus.split(",")]
        if len(set(requested))!=len(requested) or len(requested)>2: raise ValueError("duplicate/too many GPUs")
        selected=[g for i in requested for g in devices if g["index"]==i and g["idle"]]
        if len(selected)!=len(requested): selected=[]
    if not selected:
        state=dict(status="PENDING_SERVER_GPU",available_idle=sum(g["idle"] for g in devices),gpu_count_used=0,
                   jobs=info["jobs"]["stdout"],forward_calls=0,model_loads=0,manifest=access.manifest["sha256"])
        dump(out/"gpu_pending.json",state)
        return 75,state
    spec=inference_spec(access,out,selected)
    ih=digest(spec)
    env_id=digest(dict(environment=spec["environment"],hardware=spec["hardware"],kernel_registry=spec["kernel_registry"]))
    if len(spec["hardware"])!=1: raise RuntimeError("incompatible worker hardware; select one compatible device")
    binding=dict(infer_hash=ih,run_id=out.name,shard_size=args.shard_size,model="s832",manifest=access.manifest["sha256"],environment=env_id)
    bindfile=inside(out/"inference_binding.json")
    if bindfile.exists() and (not args.resume or read_json(bindfile)!=binding): raise ValueError("existing run or incompatible resume identity")
    dump(out/"inference_spec.json",spec); dump(bindfile,binding)
    folder=cache_root(ih)
    with locked(folder/"inference.lock"):
        final=inside(folder/"matches.h5")
        if receipt_path(final).is_file():
            verify(final,rows,ih,env_id)
            dump(out/"cache_manifest.json",dict(model="s832",infer_hash=ih,path=str(final),sha256=sha(final),pairs=[r["id"] for r in rows],source="verified_existing"))
            return 0,dict(status="CACHE_VERIFIED",forward_calls=0,reused=len(rows))
        chunks=partitions(rows)
        req=[dict(infer_hash=ih,environment=env_id,uuid=selected[i%len(selected)]["uuid"],rank=i,world_size=2,rows=sub,shard_size=args.shard_size) for i,sub in enumerate(chunks)]
        checkpoint={}
        offsets=[0,0]
        controlled=args.fail_after_first_shard or (args.verify_resume and not (out/"resume_checkpoint.json").exists())
        if controlled:
            rc=worker(out,access,req[0],True)
            if rc!=86: return rc or 1,dict(status="UNEXPECTED_INTERRUPT_RESULT",worker_rc=rc)
            checkpoint={e["file"]:e for e in events(out,0) if e["kind"]=="commit"}
            offsets=[len(events(out,i)) for i in (0,1)]
            dump(out/"resume_checkpoint.json",dict(committed=checkpoint,offsets=offsets,expected_rc=86,observed_rc=rc))
            if args.fail_after_first_shard: return 86,dict(status="CONTROLLED_INTERRUPT",commits=len(checkpoint))
        elif args.resume and (out/"resume_checkpoint.json").exists():
            old=read_json(inside(out/"resume_checkpoint.json"))
            checkpoint,offsets=old["committed"],old["offsets"]
        if len(selected)==2:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                jobs=[pool.submit(worker,out,access,req[i],False) for i in (0,1)]
                codes=[job.result() for job in jobs]
        else: codes=[worker(out,access,request,False) for request in req]
        if any(codes):
            observed=[e for rank in (0,1) for e in events(out,rank)]
            return next(c for c in codes if c),dict(status="WORKER_FAILED",return_codes=codes,
                forward_calls=sum(e["kind"]=="forward" for e in observed),failures=[e for e in observed if e["kind"]=="error"])
        rankfiles=[]
        for rank,sub in enumerate(chunks):
            subparts=[(resumable_path(folder/"parts"/out.name/f"rank{rank}_part{i:03}.h5",group,ih,env_id),group) for i,group in enumerate(chunk_rows(sub,args.shard_size))]
            packed=folder/f"matches_rank{rank}.h5"
            merge(packed,subparts,sub,ih,env_id)
            rankfiles.append((packed,sub))
        merge(final,rankfiles,rows,ih,env_id)
        all_events=[events(out,i) for i in (0,1)]
        reused_ids={k for e in checkpoint.values() for k in e["ids"]}
        rerun=[e["id"] for i,batch in enumerate(all_events) for e in batch[offsets[i]:] if e["kind"]=="forward" and e["id"] in reused_ids]
        stable=all(sha(inside(p))==e["sha256"] for p,e in checkpoint.items())
        if rerun or not stable: raise ValueError("committed shard changed or its pair was recomputed")
        summary=dict(status="DUAL_GPU_PASSED" if len(selected)==2 else "LOGICAL_SHARDING_PASSED",dual_gpu="PASSED" if len(selected)==2 else "DUAL_GPU_PENDING",
                     gpu_count_used=len(selected),rank_counts=[len(s) for s in chunks],worker_rc=codes,reused_ids=sorted(reused_ids),
                     repeated_committed_ids=rerun,original_shards_unchanged=stable,controlled_exit=86 if checkpoint else None,
                     forward_calls=sum(e["kind"]=="forward" for batch in all_events for e in batch))
        dump(out/"resume_check.json",summary)
        dump(out/"cache_manifest.json",dict(model="s832",infer_hash=ih,path=str(final),sha256=sha(final),pairs=[r["id"] for r in rows],
                                          ranks=[dict(file=str(p),sha256=sha(p),ids=[r["id"] for r in sub]) for p,sub in rankfiles]))
        return 0,summary
