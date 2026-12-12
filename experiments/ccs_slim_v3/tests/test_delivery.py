import json
from pathlib import Path
import numpy as np
import pytest
import torch
from experiments.ccs_slim_v2.training.checkpoints import rng_state,restore_rng
from experiments.lowtex_pro5000_hr_aug.training.optimizer import seed_all
from experiments.ccs_slim_v3.training.options import EXP,options,model_config
from experiments.ccs_slim_v3.training.worker import commit,recover
from experiments.ccs_slim_v3.training.vram_probe import admission
from experiments.ccs_slim_v3.data.texture_dropout import parameters
from experiments.ccs_slim_v3.evaluation.comparisons import order,CLASSES,classify


def test_options_and_headroom():
    for cmd in (["--mode","medium"],["--mode","full"],["--texdrop"],["--models","fixed8","--texdrop"],
                ["--mode","short","--eval-sealed-test"],["--mode","smoke","--eval-sealed-test"]):
        with pytest.raises(SystemExit):options(cmd)
    assert options(["--models","adaptive_texdrop","--texdrop"]).models==["adaptive_texdrop"]
    assert options(["--skip-baseline-reval"]).skip_baseline_reval
    assert admission(15,12,16,44,13) and not admission(13,12,16,44,13)
    assert not admission(30,35,41,44,36)
    assert EXP/"reports/smoke/x" != EXP/"reports/short/x"


def test_order_direction_and_categories():
    x=order("tp",("1029","1029/100/290"),"0to1",0,64)
    assert np.array_equal(x,order("tp",("1029","1029/100/290"),"0to1",0,64))
    for k,d,i in (("another","0to1",0),("1029/100/290","1to0",0),("1029/100/290","0to1",1)):
        assert not np.array_equal(x,order("tp",("1029",k),d,i,64))
    cases=((4,None,None),(5,None,None),(5,11,10),(5,10,11),(5,11,11),(5,10,10))
    assert [classify(dict(n_matches=n,rotation_error=r,translation_error=t,solver_status="ok" if r else "failed")) for n,r,t in cases]==list(CLASSES)


def test_native_audit_keeps_frozen_graph_bound():
    from types import SimpleNamespace
    from experiments.ccs_slim_v3.training.train_v3 import frozen_options
    a=options(["--lhg-max-delta","1.25"])
    historical=json.loads((a.v2_report/"run.json").read_text())
    fixed=frozen_options(a,SimpleNamespace(run=historical))
    assert model_config(fixed,"P4_v2",fixed=16)["lhg_max_delta"]==historical["science"]["configs"]["p4_v2"]["lhg_max_delta"]
    assert model_config(a,"adaptive")["lhg_max_delta"]==1.25
    default=options([])
    assert vars(frozen_options(default,SimpleNamespace(run=historical)))==vars(default)


def test_committed_resume_cuda(device,tmp_path):
    from experiments.lowtex_pro5000_hr_aug.data.dataset_adapter import TrainPool,table
    a=options([]);cfg=model_config(a,"adaptive_texdrop")
    cache=EXP/".cache/index"
    if not (cache/"tables.json").is_file():
        from experiments.ccs_slim_v2.training.data import prepare
        prepare(a.data_root,cache)
    visits=TrainPool(a.data_root,cache,1024,cfg)
    def ids(start):
        result=[]
        for pos in range(start,start+16):
            row=visits.row_at(pos);b=int(np.searchsorted(visits.ends,row,side="right"))
            offset=int(visits.ends[b-1]) if b else 0
            result.append(int(table(cache/(visits.bins[b]["bin"]+".npy"))[row-offset,2]))
        return result
    def create():
        m=torch.nn.Linear(4,2).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.001,foreach=False)
        return m,opt,torch.optim.lr_scheduler.CosineAnnealingLR(opt,20)
    seed_all(66);m,opt,scheduler=create()
    def update(m,opt,scheduler,start):
        sample=ids(start)
        x=torch.tensor(sample,device=device,dtype=torch.float32)[:,None].remainder(257)/257
        noise=torch.rand((16,4),device=device)
        grad=m(x+noise).square().mean();opt.zero_grad();grad.backward();opt.step();scheduler.step()
        return sample,[parameters(266,i) for i in range(start,start+16)]
    update(m,opt,scheduler,0)
    commit(tmp_path,dict(step=1,cursor=16,identity="replay",model=m.state_dict(),optimizer=opt.state_dict(),
                         scheduler=scheduler.state_dict(),rng=rng_state()),dict(step=1))
    sample,aug=update(m,opt,scheduler,16)
    target={k:v.clone() for k,v in m.state_dict().items()};lr=scheduler.get_last_lr();optstate=opt.state_dict()
    # Simulate a killed partial accumulation after loading the committed step in a fresh optimizer.
    other,op,sc=create()
    partial=other(torch.rand((3,4),device=device)).sum();partial.backward()
    del other,op,sc
    other,op,sc=create();state=recover(tmp_path/"last.json","replay")
    assert (state["step"],state["cursor"])==(1,16)
    other.load_state_dict(state["model"]);op.load_state_dict(state["optimizer"]);sc.load_state_dict(state["scheduler"]);restore_rng(state["rng"])
    ids2,aug2=update(other,op,sc,state["cursor"])
    assert sample==ids2 and aug==aug2 and lr==sc.get_last_lr() and sc.last_epoch==2
    for k,v in other.state_dict().items():torch.testing.assert_close(v,target[k],rtol=0,atol=0)
    for idx,entry in op.state_dict()["state"].items():
        for name,v in entry.items():torch.testing.assert_close(v,optstate["state"][idx][name],rtol=0,atol=0)
