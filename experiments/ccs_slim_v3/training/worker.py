"""Isolated resource trials and optimizer-boundary commits, with the same BF16 train path."""
import gc
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tqdm import tqdm
from experiments.ccs_slim_v2.training.checkpoints import save_checkpoint,rng_state,restore_rng
from experiments.ccs_slim_v2.training.trainer import update_summary
from experiments.ccs_slim_v2_diag.diag.protocol import load_cohorts,pair_key
from experiments.lowtex_pro5000_hr_aug.data.dataset_adapter import loader
from experiments.lowtex_pro5000_hr_aug.data.texture_adapter import threshold
from experiments.lowtex_pro5000_hr_aug.training.optimizer import freeze_phase,optimizer,seed_all
from experiments.lowtex_pro5000_hr_aug.training.runtime import is_memory_failure,MemoryPressure
from experiments.lowtex_pro5000_hr_aug.utils.run_io import write,read,sha,append,digest,atomic_path
from ..models.matcher import Matcher
from ..data.texture_dropout import Visits,lt_counts
from ..evaluation.development import evaluate,load,infer,group_eval_key
from ..evaluation.kernel_registry import training_kernels
from .environment import deterministic,state_digest
from .vram_probe import Guard


class TrainingMatcher(Matcher):
    save_rru_activations = False

    def pair_loss(self, data, features, injection, position):
        # Backbone, upsample and CCFI have already run under their full checkpoint policy.
        # In native pair_loss this switch controls only the two-iteration fine RRU.
        previous = self.checkpointing
        try:
            if self.save_rru_activations and previous == "full":
                self.checkpointing = "selective"
            return super().pair_loss(data, features, injection, position)
        finally:
            self.checkpointing = previous


def commit(folder,payload,row):
    step=payload["step"]
    last=folder/f"checkpoint_{step%2}.ckpt"
    save_checkpoint(last,payload)
    checksum=sha(last)
    write(folder/"updates"/f"{step:06d}.json",row)
    write(folder/"last.json",dict(step=step,cursor=payload["cursor"],identity=payload["identity"],path=last.name,sha256=checksum))
    return checksum


def recover(pointer,identity):
    info=read(pointer)
    f=pointer.parent/info["path"]
    if info["identity"]!=identity or sha(f)!=info["sha256"]:raise ValueError("checkpoint identity/integrity mismatch")
    state=torch.load(f,map_location="cpu",weights_only=False)
    if (state["step"],state["cursor"],state["identity"])!=(info["step"],info["cursor"],identity) or state["cursor"]!=16*state["step"]:
        raise ValueError("checkpoint cursor mismatch")
    return state


def train(job,guard,folder):
    a=SimpleNamespace(**job["args"])
    for k in ("repo_root","v2_report","weights","data_root","texturepoor_root"):setattr(a,k,Path(getattr(a,k)))
    cfg=job["cfg"];side=job["side"];micro=job["micro"];trial=job["trial"]
    stage=Path(job["stage"]);report=Path(job["report"]);identity=job["identity"]
    seed_all(66)
    model=TrainingMatcher(cfg,a.weights).cuda()
    model.checkpointing="full"
    initial=state_digest(model.state_dict())
    if not trial:
        init=stage.parent/"initial.json"
        if init.is_file() and read(init)["sha256"]!=initial:raise ValueError("initialization changed")
        write(init,dict(official=sha(a.weights),sha256=initial,seed=66))
    total,end=job["total"],job["end"]
    opt,scheduler=optimizer(model,total)
    scope="smoke" if a.mode=="smoke" else "full"
    cohorts,_=load_cohorts(a.repo_root,scope)
    ctx=SimpleNamespace(cohorts=cohorts,allowed={d:set(map(pair_key,v)) for d,v in cohorts.items()},
                        data_root=a.data_root,texturepoor_root=a.texturepoor_root,scope=scope)
    step=cursor=0
    saved_kernels=None
    if not trial:
        pointer=stage/"last.json"
        if not pointer.is_file() and job["start"]:pointer=stage.parent/"R1024/last.json"
        if pointer.is_file():
            data=recover(pointer,identity)
            step,cursor=data["step"],data["cursor"]
            if data["config"]!=digest(cfg) or data["total"]!=total or not job["start"]<=step<=end:
                raise ValueError("incompatible committed stage")
            model.load_state_dict(data["model"]);opt.load_state_dict(data["optimizer"]);scheduler.load_state_dict(data["scheduler"])
            saved_kernels=data.get("training_kernels")
            restore_rng(data["rng"]);del data
    cal=threshold(a.v2_report/"calibration",side)
    cache=Path(job["cache"])
    expected=job["expected"]
    sample_stop=(end-step)*16+cursor
    dataset=Visits(a.data_root,cache,side,cfg,start=cursor,stop=sample_stop)
    sampler=loader(dataset,micro,cfg) if len(dataset) else None
    it=iter(sampler) if sampler else None
    phases=[]
    # Native CUDA grid_sample backward uses atomic additions. Pin cuDNN's algorithm independently.
    torch.use_deterministic_algorithms(False)
    previous_cudnn = torch.backends.cudnn.deterministic
    torch.backends.cudnn.deterministic=True
    pbar=tqdm(total=end,initial=step,unit="update",desc=f"{cfg['model']} R{side} {'probe' if trial else 'train'}",mininterval=a.tqdm_refresh)
    try:
        with training_kernels(Path(job.get("training_kernel_path",report/"training_kernels.json")),
                              job.get("kernel_lineage",identity),saved_kernels) as selected_kernels, torch.jit.optimized_execution(False):
            # Native scripted fine-window sampling must have the same autograd path in warm and cold workers.
            while step<end:
                guard.admit(expected)
                warm=freeze_phase(model,(0 if step==0 else total) if trial else step,total)
                # Choose from this update's phase, including on a resumed worker and during probing.
                model.save_rru_activations = side == 1216 or not warm
                prob=max(0.,1-step/max(1,total*cfg["injection_end_ratio"]))
                tic=time.perf_counter()
                opt.zero_grad(set_to_none=True)
                ids=[];records=[];augs=[];texture={};loss_sum=0.
                triggers=area=pixels=active=0
                for _ in range(16//micro):
                    guard.check()
                    host=next(it)
                    b={k:v.cuda(non_blocking=True) for k,v in host.items()}
                    ids.extend(host["pair_id"].tolist());augs.extend(host["aug_key"].tolist())
                    if not trial:
                        for k,v in lt_counts(b,cfg,cal).items():texture[k]=texture.get(k,0)+v
                        triggers+=int(host["aug_trigger"].sum());area+=int(host["aug_area"].sum())
                        pixels+=int(host["aug_pixels"].sum());active+=int(host["aug_active_pixels"].sum())
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        loss,stats=model.training_loss(b,prob)
                    if not torch.isfinite(loss):raise FloatingPointError(f"nonfinite loss on IDs {ids}")
                    (loss*(micro/16)).backward()
                    loss_sum+=float(loss.detach())*micro/16
                    records.extend(stats)
                    del b,host,loss
                grad=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["gradient_clip_norm"],error_if_nonfinite=True)
                def grad_present(module):
                    return any(bool(p.grad.detach().isfinite().all() & (p.grad.detach().abs().amax()>0)) for p in module.parameters() if p.grad is not None)
                check_grad=trial or step in (0,1,math.ceil(total*.15),job["start"])
                back=grad_present(model.core.feature_backbone) if check_grad else None
                if check_grad and back==warm:raise RuntimeError("unexpected Conv-Mamba gradient status")
                guard.check()
                opt.step();scheduler.step();torch.cuda.synchronize()
                elapsed=time.perf_counter()-tic
                step+=1;cursor+=16
                metrics=update_summary(records)
                mem=guard.snapshot()
                row=dict(step=step,cursor=cursor,model=cfg["model"],resolution=side,phase="head_only" if warm else "end_to_end",
                    pair_ids=ids,visit_ids_sha=digest(ids),augmentation_sha=digest(augs),lr=[g["lr"] for g in opt.param_groups],
                    loss=loss_sum,grad=float(grad),backbone_gradient=back,metrics=metrics,texture=dict(texture,triggered=triggers,visits=16,
                    area=area,pixels=pixels,selected_pixels=active),seconds=elapsed,pairs_s=16/elapsed,micro=micro,
                    memory=mem,optimizer_state=len(opt.state),injection=prob,rru_saved_activations=model.save_rru_activations,
                    runtime_revision=job.get("runtime_revision"))
                if trial:phases.append(row)
                else:
                    payload=dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),rng=rng_state(),
                                 step=step,cursor=cursor,identity=identity,config=digest(cfg),total=total,side=side,amp="bfloat16",aug_cursor=cursor,
                                 fine_cursor=cursor,sampler_cursor=cursor,phase=row["phase"],initial_sha=initial,
                                 training_kernels=selected_kernels)
                    commit(stage,payload,row)
                    if step%a.log_every==0 or step in (job["start"]+1,end):
                        append(report/"train.log",dict(event="update",**{k:row[k] for k in ("model","resolution","phase","step","cursor","loss","lr","seconds","pairs_s","micro","memory")}))
                pbar.set_description(f"{cfg['model']} R{side} {row['phase']} {'probe' if trial else 'train'}")
                pbar.set_postfix_str(f"loss {loss_sum:.3f} route {metrics.get('route_loss',0):.3f} rank {metrics.get('rank_loss',0):.3f} "
                                    f"lr {row['lr'][0]:.1e}/{row['lr'][1]:.1e} {mem['reserved_gib']:.1f}/{guard.cap:g}GiB {16/elapsed:.2f}p/s")
                pbar.update(1)
    finally:
        torch.backends.cudnn.deterministic=previous_cudnn
        pbar.close()
        if it is not None and hasattr(it,"_shutdown_workers"):it._shutdown_workers()
    free_rng=rng_state()
    deterministic()
    model.eval();opt.zero_grad(set_to_none=True);torch.cuda.empty_cache()
    if trial:
        dom="md";b,_=load(ctx,dom,cohorts[dom][0],side)
        val=infer(model,b,False)
        matches=len(val["fine_coord_0"]);del val,b
        if len(phases)!=2 or not phases[1]["backbone_gradient"] or not phases[1]["optimizer_state"]:raise RuntimeError("invalid real probe")
        return dict(phases=phases,pairs_s=32/sum(r["seconds"] for r in phases),validation_switch_matches=matches,memory=guard.snapshot())
    last=read(stage/"last.json")
    eval_id=group_eval_key(identity,cfg["model"],side,last["sha256"],scope,job["eval_signature"])
    result=evaluate(ctx,a,model,cfg["model"],side,stage/"dev",eval_id,guard)
    append(report/"train.log",dict(event="development",model=cfg["model"],side=side,step=step,metrics=result["result"]))
    restore_rng(free_rng)
    return dict(step=step,cursor=cursor,checkpoint=last,dev=eval_id,memory=guard.snapshot())


def main(path):
    job=read(path);folder=Path(path).parent;guard=None
    try:
        deterministic()
        # v2 training uses ordinary BF16 kernels. Strict FP16 is restored at the eval boundary.
        if not torch.cuda.is_bf16_supported():raise RuntimeError("native BF16 is required")
        guard=Guard(job["cap"],folder/"memory.json")
        result=train(job,guard,folder);result.update(status="PASS");code=0
    except Exception as exc:
        resource=is_memory_failure(exc) or isinstance(exc,MemoryPressure)
        unsupported="CUDA error: invalid configuration argument" in str(exc)
        code=75 if resource else 76 if job["trial"] and unsupported else 1
        result=dict(status="RESOURCE" if resource else "UNSUPPORTED_LAUNCH" if code==76 else "ERROR",error=str(exc),trace=traceback.format_exc(),
                    memory=getattr(guard,"last",None))
        print(result["trace"],file=sys.stderr,flush=True)
    finally:
        if guard:guard.close()
    write(folder/"result.json",dict(result,attempt=job["attempt"]))
    return code


if __name__=="__main__":sys.exit(main(Path(sys.argv[1])))
