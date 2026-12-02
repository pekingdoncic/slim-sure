"""One process per trial, training profile or inference pass."""
import sys
from argparse import Namespace
from pathlib import Path
from ..common import DEV, EXP, OLD, append, config, read, sha, write


def unpack(values):
    args=Namespace(**values)
    for k in ("repo_root","data_root","texturepoor_root","scannet_root","scannet_index_root",
              "weights","baseline_report","report"):
        if getattr(args,k,None) is not None:
            setattr(args,k,Path(getattr(args,k)))
    return args


def run(job, guard):
    import torch
    from ..models.matcher import CCSMatcher
    from ..evaluation.dev import evaluate
    from ..evaluation.efficiency import benchmark
    from experiments.lowtex_pro5000_hr_aug.training.optimizer import seed_all
    directory=Path(job["directory"])
    args=unpack(job["options"])
    report=args.report
    cfg=job["cfg"]
    side,action=job["side"],job["action"]
    if action in ("train","trial"):
        if job["precision"]=="bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 unsupported on this device")
        from .trainer import train_stage
        result=train_stage(args,cfg,job,guard,probe=action=="trial")
        guard.poll()
        return dict(status="PASS",pairs_per_s=result["pairs_per_s"],seconds_per_step=result["seconds_per_step"],
                    phases=result["probe_updates"],backbone_gradient_observed=result["backbone_gradient_observed"],
                    memory=guard.snapshot(),checkpointing=job["checkpointing"])
    if action=="sealed":
        from .sealed import require_sealed
        require_sealed(args)
        selected=read(report/"selection.json")["p4_v2"]
        if cfg!=read(report/"run.json")["science"]["configs"]["p4_v2"] or job.get("checkpoint_sha")!=selected["sha256"]:
            raise PermissionError("sealed worker received a different model or checkpoint")
    seed_all(cfg["seed_model"])
    model=CCSMatcher(cfg,args.weights).cuda().eval()
    if job.get("checkpoint"):
        path=Path(job["checkpoint"])
        if sha(path)!=job["checkpoint_sha"]:
            raise ValueError("checkpoint hash mismatch")
        state=torch.load(path,map_location="cpu",weights_only=False)
        if state["identity"]!=job.get("checkpoint_identity",job["identity"]) or state["side"]!=side:
            raise ValueError("checkpoint identity/resolution mismatch")
        model.load_state_dict(state["model"],strict=True)
        del state
    if action=="benchmark":
        v=benchmark(model,args,side,directory,report/"calibration","float16",guard,args.mode=="smoke")
    elif action in ("eval","replay","sealed"):
        split="test" if action=="sealed" else "quick" if args.mode=="smoke" else "dev"
        v=evaluate(model,args,side,job["domain"],split,directory,report/"calibration","float16",
                   guard,keep_grids=action=="replay")
    else:
        raise ValueError(action)
    return dict(status=v["status"],reason=v.get("reason"),memory=guard.snapshot())


def main(path):
    from experiments.lowtex_pro5000_hr_aug.training.runtime import is_memory_failure
    from .vram_probe import Guard
    import traceback
    job=read(Path(path))
    directory=Path(job["directory"])
    guard=None
    try:
        guard=Guard(job["options"]["vram_cap_gib"],directory/"memory.json")
        result=run(job,guard)
        code=0
    except Exception as exc:
        error = str(exc)
        status, code = "ERROR", 1
        if is_memory_failure(exc):
            status, code = "RESOURCE_PRESSURE", 75
        elif (job["action"] == "trial" and isinstance(exc, RuntimeError)
              and error.partition("\n")[0].strip() == "CUDA error: invalid configuration argument"):
            # This isolated worker cannot launch this shape. Other trials get fresh CUDA contexts.
            status = "UNSUPPORTED_LAUNCH"
        result = dict(status=status, error=error, trace=traceback.format_exc())
        if guard and hasattr(guard,"last"):
            result["memory"]=guard.last
        elif (directory/"memory.json").is_file():
            result["memory"]=read(directory/"memory.json")
        if hasattr(exc,"record"):
            append(Path(job["report"])/"edge_budget_events.jsonl",dict(exc.record,model=job["model"],side=job["side"]))
        if job["action"] == "trial" and status in ("RESOURCE_PRESSURE", "UNSUPPORTED_LAUNCH"):
            print(f"[probe {job['model']} R{job['side']} micro={job['micro']}] "
                  f"{status} — {error.splitlines()[0]} (details in {directory/'result.json'})",
                  file=sys.stderr, flush=True)
        else:
            print(result["trace"], file=sys.stderr, flush=True)
    finally:
        if guard:
            guard.close()
    write(directory/"result.json",dict(result,attempt=job.get("attempt")))
    return code


if __name__=="__main__":
    sys.exit(main(sys.argv[1]))
