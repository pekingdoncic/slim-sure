"""Capture the actual first post-transition commit and compare against the independent real replay."""
import math
import json
import os
from pathlib import Path
import time
import argparse

import torch
from experiments.lowtex_pro5000_hr_aug.utils.run_io import sha,read,write


# Same-microbatch, single-step BF16 CUDA replay. Max error and relative L2 must both pass.
REPLAY_LIMITS = {"state": {"max_abs": 2e-5, "relative_l2": 1e-7},
                 "optimizer": {"max_abs": 5e-4, "relative_l2": 2e-5}}


def first_backbone_update(previous, current, other):
    """First AdamW update can differ by up to twice its LR if a near-zero gradient changes sign."""
    total = previous["total"]
    boundary = math.ceil(.15*total)
    if previous["step"]!=boundary or current["step"]!=other["step"] or current["step"]!=boundary+1:
        raise ValueError("not the first unfrozen optimizer update")
    def peak(backbone):
        return max(float((v.double()-other["model"][k].double()).abs().max())
                   for k,v in current["model"].items() if k.startswith("core.feature_backbone.")==backbone and v.numel())
    return dict(total=total,lr=previous["optimizer"]["param_groups"][0]["lr"],
                backbone_max_abs=peak(True),existing_max_abs=peak(False))


def validate_replay(record):
    fresh = record.get("first_backbone_update")
    model_limit = REPLAY_LIMITS["state"]["max_abs"]
    if fresh is not None:
        lr = fresh["lr"]
        if (not 0 < lr <= 2e-5 or record["step"]!=math.ceil(.15*fresh["total"])+1
                or not 0 <= fresh["existing_max_abs"] <= model_limit
                or not 0 <= fresh["backbone_max_abs"] <= 2*lr+1e-8
                or max(fresh["existing_max_abs"],fresh["backbone_max_abs"])!=record["state"]["max_abs"]):
            raise ValueError("first backbone update exceeds its AdamW or existing-parameter bound")
        model_limit = max(model_limit, 2*lr+1e-8)
    for name, limits in REPLAY_LIMITS.items():
        stats = record[name]
        if not (stats["elements"] > 0 and 0 <= stats["unequal_elements"] <= stats["elements"]):
            raise ValueError(f"invalid {name} replay counts")
        for metric, limit in limits.items():
            if name=="state" and metric=="max_abs":
                limit = model_limit
            value = stats[metric]
            if not math.isfinite(value) or not 0 <= value <= limit:
                raise ValueError(f"replay {name}.{metric}={value} exceeds [0, {limit}]")


def compare_tensors(values):
    peak=total=norm=0.;unequal=count=0
    for a,b in values:
        count+=a.numel()
        if torch.equal(a,b):norm+=float(a.double().square().sum());continue
        delta=a.double()-b.double()
        unequal+=int((a!=b).sum());peak=max(peak,float(delta.abs().max()))
        total+=float(delta.square().sum());norm+=float(a.double().square().sum())
    return dict(max_abs=peak,relative_l2=(total/max(norm,1e-30))**.5,unequal_elements=unequal,elements=count)


def main(folder,reference="rru_saved"):
    stage=folder/"groups/fixed8/R1216"
    source=folder/"engineering_replay"/reference/"R1216"
    if not (source/"last.json").is_file():raise FileNotFoundError("controlled real replay")
    scratch=folder/"engineering_replay"
    pinned=scratch/"formal_step11.ckpt"
    while not pinned.is_file():
        pointer=stage/"last.json"
        if pointer.is_file():
            r=read(pointer)
            if r["step"]==11:
                os.link(stage/r["path"],pinned)
                if sha(pinned)!=r["sha256"]:raise ValueError("post-transition update changed during capture")
            elif r["step"]>12:raise RuntimeError("step 11 no longer available")
        if not pinned.is_file():time.sleep(1)
    diag=read(source/"last.json")
    x=torch.load(source/diag["path"],map_location="cpu",weights_only=False)
    y=torch.load(pinned,map_location="cpu",weights_only=False)
    for k in ("step","cursor","aug_cursor","fine_cursor","sampler_cursor","config","identity","scheduler","initial_sha"):
        if x[k]!=y[k]:raise ValueError(f"replay metadata mismatch {k}")
    rows=[read(d/"updates/000011.json") for d in (source,stage)]
    for k in ("pair_ids","visit_ids_sha","augmentation_sha","lr","phase"):
        if rows[0][k]!=rows[1][k]:raise ValueError(f"next committed visit mismatch {k}")
    model=compare_tensors([(a,y["model"][k]) for k,a in x["model"].items()])
    opt=compare_tensors([(v,y["optimizer"]["state"][i][k]) for i,st in x["optimizer"]["state"].items() for k,v in st.items() if torch.is_tensor(v)])
    out=dict(step=x["step"],cursor=x["cursor"],lr=rows[0]["lr"],pair_ids=rows[0]["pair_ids"],aug=rows[0]["augmentation_sha"],
             micro=[r["micro"] for r in rows],loss=[r["loss"] for r in rows],state=model,optimizer=opt,
             rng_cpu_equal=torch.equal(x["rng"][2],y["rng"][2]),rng_cuda_equal=torch.equal(x["rng"][3],y["rng"][3]),
             formal_sha=sha(pinned),controlled_sha=diag["sha256"])
    if reference == "rru_saved_equal_micro":
        if out["micro"][0] != out["micro"][1] or sha(source/diag["path"]) != diag["sha256"]:
            raise ValueError("replay microbatch or source checkpoint differs")
        validate_replay(out)
    write(scratch/("step11_comparison.json" if reference=="rru_saved" else "step11_equal_micro.json"),out)
    print(json.dumps(out,ensure_ascii=False))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path);p.add_argument("--reference",default="rru_saved")
    args=p.parse_args();main(args.folder.resolve(),args.reference)
