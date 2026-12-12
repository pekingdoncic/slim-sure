"""Benchmark native Triton tiles using train visit zero, without pose or development labels."""
import argparse
from pathlib import Path
import torch
import triton
from experiments.ccs_slim_v2.models.matcher import CCSMatcher
from experiments.lowtex_pro5000_hr_aug.data.dataset_adapter import TrainPool
from experiments.ccs_slim_v2_diag.diag.protocol import read,write
from experiments.ccs_slim_v3.training.environment import deterministic
from experiments.ccs_slim_v3.training.options import options,EXP
from experiments.ccs_slim_v3.evaluation.kernel_registry import tuners,REGISTRY


def main():
    a=options([]);deterministic()
    j=read(a.v2_report/"run.json");s=read(a.v2_report/"selection.json")["p4_v2"]
    cfg=j["science"]["configs"]["p4_v2"]
    m=CCSMatcher(cfg,a.weights).cuda().eval()
    m.load_state_dict(torch.load(s["path"],map_location="cpu",weights_only=False)["model"])
    registered={}
    visits=[]
    for side in (1024,1216):
        sample=TrainPool(a.data_root,EXP/".cache/index",side,cfg,start=0,stop=1)[0]
        visits.append(dict(side=side,pair_id=sample["pair_id"],position=0))
        b={k:v[None].cuda() for k,v in sample.items() if isinstance(v,torch.Tensor)}
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):m(b,diagnostics=False)
        del b
    for name,t in tuners().items():
        if t.cache:
            registered[name]=[dict(key=list(key),config=c.all_kwargs()) for key,c in t.cache.items()]
    if not registered:raise ValueError("no native tuning results")
    if REGISTRY.exists():raise FileExistsError(REGISTRY)
    write(REGISTRY,dict(torch=str(torch.__version__),triton=triton.__version__,gpu=str(torch.cuda.get_device_properties(0).uuid),
                        capability=torch.cuda.get_device_capability(),visits=visits,kernels=registered,policy="one native timing calibration; no developer-set scores"))
    print([(k,len(v)) for k,v in registered.items()])


if __name__=="__main__":main()
