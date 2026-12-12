"""Measure DS call sites in real native BF16 training independently of committed optimizer visits."""
import argparse
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
import torch
from torch.utils.checkpoint import CheckpointError
from experiments.ccs_slim_v2.models.matcher import CCSMatcher
from experiments.ccs_slim_v2_diag.diag.protocol import sha,read,write
from experiments.lowtex_pro5000_hr_aug.training.optimizer import seed_all,freeze_phase
from experiments.lowtex_pro5000_hr_aug.data.dataset_adapter import TrainPool
from experiments.ccs_slim_v3.training.options import options,EXP
from experiments.ccs_slim_v3.evaluation.audit import Audit
from experiments.ccs_slim_v3.training.vram_probe import Guard


def keep_rru_activations(fn,*args,use_reentrant=False):
    return fn(*args)


def observe(model,batch,save_rru):
    probe=Audit()
    site="experiments.ccs_slim_v2.models.matcher.checkpoint"
    storage=patch(site,keep_rru_activations) if save_rru else nullcontext()
    with storage,probe.instrument(model):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss,_=model.training_loss(batch,0.)
        probe.phase="backward"
        loss.backward()
    return probe.records()


def main():
    p=argparse.ArgumentParser();p.add_argument("run",type=Path);fd=p.parse_args().run
    arg=read(fd/"resolved_config.json")["arguments"];a=options(["--v2-report",arg["v2_report"],"--weights",arg["weights"],"--data-root",arg["data_root"]])
    r=read(a.v2_report/"run.json");sel=read(a.v2_report/"selection.json")["p4_v2"];cfg=r["science"]["configs"]["p4_v2"]
    if sha(sel["path"])!=sel["sha256"]:raise ValueError("frozen P4 mismatch")
    guard=Guard(arg["vram_cap_gib"],fd/"v2_audit/backward_memory.json")
    results=[]
    try:
        for j,side in enumerate((1024,1216)):
            guard.admit(8 if side==1024 else 10)
            seed_all(66);model=CCSMatcher(cfg,a.weights).cuda()
            model.load_state_dict(torch.load(sel["path"],map_location="cpu",weights_only=False)["model"])
            model.checkpointing="full";freeze_phase(model,20,20)
            visits=TrainPool(a.data_root,EXP/".cache/index",side,cfg,start=j,stop=j+1)
            item=visits[0];b={k:(v if torch.is_tensor(v) else torch.tensor(v))[None].cuda() for k,v in item.items()}
            # Warm the native fine-window code before its first checkpoint recomputation.
            # No optimizer, sampler or normalization state is advanced in this diagnostic.
            freeze_phase(model,0,20)
            with patch("experiments.ccs_slim_v2.models.matcher.checkpoint",keep_rru_activations):
                with torch.autocast("cuda",dtype=torch.bfloat16):
                    warm,_=model.training_loss(b,0.)
                warm.backward()
            del warm
            model.zero_grad(set_to_none=True)
            freeze_phase(model,20,20)
            policy="full_native_recompute"
            failure=None
            try:
                rows=observe(model,b,False)
            except CheckpointError as exc:
                failure=str(exc)
            if failure is not None:
                # The native module's only local checkpoint call wraps its two RRU iterations.
                # All sparse/graph calls and their checkpointing still execute through native v2.
                (fd/"v2_audit"/f"R{side}_native_rru_recompute.log").write_text(failure)
                model.zero_grad(set_to_none=True)
                seed_all(66)
                policy="native_rru_saved_activations"
                rows=observe(model,b,True)
            counts={p:sum(v["operation"]=="full_dual_softmax" and v["phase"]==p for v in rows) for p in ("forward","backward")}
            if counts!={"forward":1,"backward":0}:raise RuntimeError(f"unexpected production DS count {counts}")
            results.append(dict(pair_id=item["pair_id"],logical_visit=j,side=side,counts=counts,operations=rows,
                                rru_storage=policy,warmup="head_only, identical pair, native RRU activations retained",
                                recompute_failure=(f"R{side}_native_rru_recompute.log" if failure else None)))
            del model,b;torch.cuda.empty_cache()
    finally:guard.close()
    write(fd/"v2_audit/training_backward.json",dict(status="PASS",rows=results,mode="diagnostic, real train visits; no optimizer or sampler commit"))


if __name__=="__main__":main()
