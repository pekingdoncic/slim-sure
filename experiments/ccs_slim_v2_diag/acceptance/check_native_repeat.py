"""Read-only investigation of native GPU repeatability on the registered 8-pair cohort."""
import os
import json
import torch
from experiments.ccs_slim_v2_diag.diag.run import arguments
from experiments.ccs_slim_v2_diag.diag.context import build
from experiments.ccs_slim_v2_diag.diag import native
from experiments.ccs_slim_v2_diag.diag.scan_engine import reference_set
from experiments.ccs_slim_v2_diag.diag.sweep_k_thr import Config,applied
from experiments.ccs_slim_v2_diag.diag.protocol import HERE,write,pair_key
from experiments.lowtex_pro5000_hr_aug.training.optimizer import seed_all
args=arguments(["--mode","smoke"]);ctx=build(args)
seed_all(66)
m=native.load_model(ctx,"p4_v2");cfg=Config(16,float(m.core.coarse_match_thres))
results=[]
for deterministic in (False,True):
    torch.use_deterministic_algorithms(deterministic)
    for dom,id_ in (("md",1),("tp",1),("md",0),("tp",0)):
        row=ctx.cohorts[dom][id_];old=reference_set(ctx,dom)[0][pair_key(row)]
        b,meta=native.load_pair(ctx,dom,row);first=None
        for mode in ("native","native_repeat","diagnostic_no_grad","inference"):
            seed_all(66)
            with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
                if mode=="inference":d=native.forward(m,b,dom=="md",cfg)
                else:
                    d=dict(b)
                    if mode=="diagnostic_no_grad":
                        with applied(m,cfg):m(d,diagnostics=dom=="md")
                    else:m(d,diagnostics=dom=="md")
                x=native.extract(d,meta)
            met=native.original_pose(meta,x["p"],x["q"])
            result=dict(deterministic=deterministic,domain=dom,pair_id=row["pair_id"],mode=mode,
                        n=len(x["p"]),pose=met["error"],historical_n=old["matches"],historical_pose=old["error"],
                        difference=native.compare(first,x) if first is not None else {})
            if first is None:first=x
            results.append(result);del d
            print(deterministic,dom,id_,mode,len(x["p"]),old["matches"],met["error"],list(result["difference"]),flush=True)
        del b
    write(HERE/"acceptance/native_repeat.json",results)
