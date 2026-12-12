"""Rebuild historical evaluation keys with the exact digest of each originating pipeline."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tpbase import *

def lineage(out):
    import torch
    sys.path.insert(0,str(ROOT))
    from experiments.lowtex_pro5000_hr_aug.utils.run_io import digest as training_digest
    full=read(V3/"identity.json");base=full["details"]["base"];cfg=full["details"]["groups"]["fixed8"]
    stage=read(V3/"groups/fixed8/R1216/stage.json")
    check(training_digest([full["identity"],cfg,"fixed8"])==stage["identity"],"F8 stage lineage")
    sig=training_digest([base[k] for k in ("forward","solver_protocol","samples","hardware")])
    dgid=read(DG/"identity.json")["identity"]
    rows=[]
    for m,k,thr in (("F8",8,.1),("P8",8,.1),("P6",6,.2),("P16",16,.1),("P6_01",6,.1)):
        if m=="F8":
            key=training_digest([stage["identity"],"fixed8",1216,F8SHA,base["cohort"],sig])
            loader="ccs_slim_v3/training/train_v3.py + evaluation/development.py::infer"
        elif m.startswith("P6"):
            c=dict(k=k,thr=thr,top_n=None,residual=1,key=DIRS[m].parent.name)
            key=digest([dgid,"p4_v2",c])
            loader="ccs_slim_v2_diag/diag/native.py::load_model + scan_engine.py::scan"
        else:
            label="K"+str(k)
            actual=dict(cfg,model=label,k_low=k,k_high=k,router_topk=k)
            key=digest([base,label,actual,P4SHA])
            loader="ccs_slim_v3/evaluation/baselines.py::frozen/zero_training"
        check(key==IDS[m],"reconstructed "+m+" forward identity")
        rows.append(dict(model=m,K=k,coarse_thr=thr,norm_fraction=None,side=1216,active=1200,pad="right/bottom",LHG=True,RRU=2,batch=1,precision="deterministic float16",top_n=None,weights_sha256=F8SHA if m=="F8" else P4SHA,
            selected_step=8000 if m=="F8" else 7000,exposures=128000 if m=="F8" else 112000,entry=loader,rebuilt_cache_identity=key))
    official=torch.load(ROOT/"ckpt/megadepth_19epochs.ckpt",map_location="cpu",weights_only=False)
    rows.append(dict(model="S832",K=None,coarse_thr=.1,norm_fraction=.30,side=832,active=832,pad="right/bottom",LHG=False,RRU=4,batch=1,precision="deterministic float16",top_n=None,weights_sha256=OFFSHA,
          selected_step=int(official["global_step"]),epoch_zero_based=int(official["epoch"]),exposures=None,entry="src.slim.SLiM(cfg.MODEL) + strict official state_dict; tpmodel.py::patched_norm",rebuilt_cache_identity=read(out/"S832_forward_identity.json")["identity"] if (out/"S832_forward_identity.json").is_file() else None))
    csvout(out/"model_lineage.csv",rows)
    return rows
