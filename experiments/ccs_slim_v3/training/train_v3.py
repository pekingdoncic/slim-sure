import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime,timezone
from pathlib import Path

from experiments.ccs_slim_v2.common import BUDGET
from experiments.lowtex_pro5000_hr_aug.utils.run_io import append,digest,lock,read,sha,write
from .options import EXP,options,model_config


def json_args(a):
    return {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}


def frozen_options(a,ctx):
    from copy import copy
    fixed=copy(a)
    fixed.lhg_max_delta=ctx.run["science"]["configs"]["p4_v2"]["lhg_max_delta"]
    return fixed


def launch(job,directory):
    token=uuid.uuid4().hex
    dest=directory/"attempts"/token
    spec=dest/"job.json"
    write(spec,dict(job,attempt=token))
    env=dict(os.environ)
    fd=int(env["CCS_V3_LOCK_FD"])
    result=subprocess.run([sys.executable,"-m","experiments.ccs_slim_v3.training.worker",str(spec)],env=env,pass_fds=(fd,))
    path=dest/"result.json"
    if not path.exists():raise RuntimeError(f"worker exited {result.returncode} without receipt, {dest}")
    r=read(path)
    if r["attempt"]!=token:raise ValueError("stale worker receipt")
    return result.returncode,dict(r,attempt_dir=str(dest))


def choose(a,job,stage):
    from .vram_probe import admission,estimate,free_gib,wait_for_capacity
    root=stage/"probe";trials=[];previous=None
    history=root/"trials.json"
    prior=read(history) if history.exists() else {}
    for micro in (2,4,8,16):
        protocol="probe_head_e2e_adam_validation_rru_by_phase_v2"
        key=digest([job["identity"],job["cfg"],job["side"],micro,protocol,a.vram_cap_gib,job["runtime_revision"]])
        if str(micro) in prior and prior[str(micro)].get("key")==key and prior[str(micro)]["status"]=="PASS":
            row=prior[str(micro)]
        else:
            target=estimate(a,job["side"],micro,previous)
            free=free_gib()
            if not admission(free,0,target,a.vram_cap_gib,1):
                row=dict(status="UNSAFE_TO_PROBE",expected=target,free=free,reason="10 GiB free / 40 GiB reserved / process cap",micro=micro,key=key)
            else:
                tic=time.monotonic()
                code,result=launch(dict(job,trial=True,start=0,end=2,total=2,micro=micro,expected=target),root/f"b{micro}")
                row=dict(result,micro=micro,key=key,expected=target,free=free,wall_s=time.monotonic()-tic)
                if code not in (0,75,76):raise RuntimeError(f"probe failed: {result.get('trace')}")
            prior[str(micro)]=row;write(history,prior)
        trials.append(row)
        if row["status"]=="PASS": previous=row["memory"]["reserved_gib"]
        else: previous=None
    valid=sorted((r for r in trials if r["status"]=="PASS"),key=lambda r:-r["pairs_s"])
    if valid:
        write(root/"selected.json",dict(selected=valid[0]["micro"],eligible=[r["micro"] for r in valid],trials=str(history)))
    else:
        def retryable(trial):
            memory = trial.get("memory") or {}
            return (trial["status"]!="UNSUPPORTED_LAUNCH"
                    and admission(float("inf"),0.,trial["expected"],a.vram_cap_gib,1.)
                    and (memory.get("peak_reserved_gib") or memory.get("reserved_gib") or 0.)<=40.
                    and (memory.get("peak_process_gib") or 0.)<=a.vram_cap_gib)
        if not any(retryable(t) for t in trials):
            raise ValueError(f"no supported microbatch can fit the configured cap {a.vram_cap_gib:g} GiB; see {history}")
    return valid


def train_stage(ctx,a,group,side,start,end,total):
    import torch
    from .worker import recover
    from .vram_probe import admission,estimate,free_gib,wait_for_capacity
    from ..evaluation.baselines import reset
    from ..evaluation.development import benchmark, eval_signature, group_eval_key
    from ..models.matcher import Matcher
    from .vram_probe import Guard
    stage=ctx.folder/"groups"/group/f"R{side}"
    cfg=model_config(a,group)
    identity=digest([ctx.identity,cfg,group])
    signature=eval_signature(ctx.base)
    job=dict(identity=identity,args=json_args(a),cfg=cfg,side=side,stage=str(stage),report=str(ctx.folder),start=start,end=end,
             total=total,cache=str(ctx.cache),cap=a.vram_cap_gib,trial=False,kernel_lineage=ctx.identity,runtime_revision=sha(EXP/"training/worker.py"),eval_signature=signature)
    stage.mkdir(parents=True,exist_ok=True)
    success=stage/"stage.json";wall_start=time.monotonic();history=stage/"wall.json"
    prior_wall=read(history)["seconds"] if history.exists() else 0.
    if success.exists():
        record=read(success)
        if record["identity"]!=identity:raise ValueError("completed stage identity mismatch")
        saved=recover(stage/"last.json",identity)
        if saved["step"]!=end:raise ValueError("completed step mismatch")
        del saved
        from ..evaluation.baselines import eval_valid
        full_eval_id=group_eval_key(identity,group,side,read(stage/"last.json")["sha256"],ctx.scope,signature)
        if record["result"]["dev"]!=full_eval_id or not eval_valid(stage/"dev",full_eval_id,ctx):success_valid=False
        else:success_valid=True
    else:success_valid=False
    if not success_valid:
        valid=choose(a,job,stage)
        while not valid:
            wait_for_capacity(estimate(a,side,2),a.vram_cap_gib)
            time.sleep(5);valid=choose(a,job,stage)
        while True:
            candidates=[r for r in valid if admission(free_gib(),0,r["memory"]["reserved_gib"]*1.02,a.vram_cap_gib,1)]
            if not candidates:
                wait_for_capacity(min(r["memory"]["reserved_gib"]*1.02 for r in valid),a.vram_cap_gib);continue
            candidate=candidates[0]
            code,result=launch(dict(job,micro=candidate["micro"],expected=candidate["memory"]["reserved_gib"]*1.02),stage/"formal")
            write(history,dict(seconds=prior_wall+time.monotonic()-wall_start))
            if not code:break
            if code!=75:raise RuntimeError(f"{group} R{side}: {result.get('trace')}")
            append(stage/"resource_retries.jsonl",dict(micro=candidate["micro"],reason=result["error"],time=time.time()))
            if len(valid)>1:valid.remove(candidate)
            else:
                wait_for_capacity(candidate["memory"]["reserved_gib"]*1.02,a.vram_cap_gib);time.sleep(5)
        record=dict(identity=identity,result=result,seconds=read(history)["seconds"])
        write(success,record)
    if side==1216:
        saved=recover(stage/"last.json",identity)
        model=Matcher(cfg,a.weights).cuda().eval();model.load_state_dict(saved["model"]);del saved
        guard=Guard(a.vram_cap_gib,stage/"timing_memory.json")
        try:benchmark(ctx,a,model,group,stage/"speed",digest([identity,read(stage/"last.json")["sha256"]]),guard)
        finally:guard.close()
        del model;reset()


def main(argv=None):
    a=options(argv)
    from .vram_probe import estimate, require_possible
    for side in (1024, 1216):
        require_possible(estimate(a, side, 2), a.vram_cap_gib)
    if a.check_config:
        print(json.dumps(dict(mode=a.mode,models=a.models,updates=BUDGET[a.mode],exposures=sum(BUDGET[a.mode])*16,
                              configs={g:model_config(a,g) for g in a.models},sealed="NOT_RUN"),default=str));return
    if a.resume_pipeline and not a.run_id:raise ValueError("resume requires the original --run-id")
    a.run_id=a.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    folder=EXP/"reports"/a.mode/a.run_id
    folder.mkdir(parents=True,exist_ok=True)
    import fcntl
    with (folder/"run.lock").open("a") as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        os.environ["CCS_V3_LOCK_FD"]=str(lease.fileno())
        if (folder/"run.json").exists() and not a.resume_pipeline:raise ValueError("run exists; use --resume-pipeline")
        def status(phase,**kw):
            v=dict(mode=a.mode,run_id=a.run_id,path=str(folder),phase=phase,utc=datetime.now(timezone.utc).isoformat(),**kw)
            write(folder/"run.json",v)
            write(EXP/"reports"/f"progress_{a.mode}.json",v)
        status("preflight")
        tic=time.monotonic()
        try:
            from .environment import context
            from .vram_probe import Guard,wait_for_capacity
            from ..evaluation.baselines import audit_native,unified,zero_training,reset
            wait_for_capacity(3,a.vram_cap_gib)
            ctx=context(a,folder)
            write(folder/"resolved_config.json",dict(arguments=json_args(a),groups={g:model_config(a,g) for g in a.models},budget=BUDGET[a.mode]))
            guard=Guard(a.vram_cap_gib,folder/"eval_memory.json")
            try:
                frozen_args=frozen_options(a,ctx)
                status("v2_audit");audit_native(ctx,frozen_args,guard)
                status("eval_baselines_unified");unified(ctx,a,guard)
                status("frozen_routes");zero_training(ctx,frozen_args,guard)
            finally:guard.close()
            reset()
            steps=BUDGET[a.mode];total=sum(steps)
            for group in a.models:
                for side,start,end in ((1024,0,steps[0]),(1216,steps[0],total)):
                    status("training",group=group,side=side)
                    train_stage(ctx,a,group,side,start,end,total)
            status("reports")
            from .summarize_results import rebuild
            rebuild(folder)
            status("COMPLETE",identity=ctx.identity,wall_this_invocation_s=time.monotonic()-tic)
        except BaseException as e:
            status("INTERRUPTED" if isinstance(e,KeyboardInterrupt) else "ERROR",error=repr(e),wall_this_invocation_s=time.monotonic()-tic)
            raise


if __name__=="__main__":main()
