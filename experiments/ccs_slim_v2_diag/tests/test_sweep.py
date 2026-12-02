from types import SimpleNamespace
import numpy as np
import torch
from experiments.lowtex_pro5000_hr_aug.models.sparse_dual_softmax import select_mnn,dual_logp
from experiments.lowtex_pro5000_hr_aug.models.block_router import BlockRouter
from experiments.lowtex_pro5000_hr_aug.utils.run_io import config
from experiments.ccs_slim_v2_diag.diag.sweep_k_thr import Config,applied,top_indices,thresholds,pick_b,pick_c,pick,pareto
from experiments.ccs_slim_v2_diag.diag.native import replay_threshold,compare

def test_selection_in_native_modules_and_replay():
    core=SimpleNamespace(coarse_match_thres=.1,max_coarse_matches=6)
    def coarse(d):d.update(i_idx_c=d["spv_i_ids"],j_idx_c=d["spv_j_ids"])
    core._get_coarse_coord_train=coarse
    core._fine_correlation=lambda d:None
    core._get_fine_coord_test=lambda d:None
    core._refinement=lambda d:None
    cfg=dict(config("P3"),router_topk=1)
    m=SimpleNamespace(core=core,cfg=cfg,router=BlockRouter(cfg),graph=SimpleNamespace(out=torch.nn.Identity()))
    keys=torch.tensor([0,4,8]); lp=torch.log(torch.tensor([.9,.4,.2]))
    prefix=dict(keys=keys,logp=lp,mask0=torch.ones(3,dtype=torch.bool))
    for t,expected in [(.5,[0]),(.2,[0,1,2]),(1.,[])]:
        with applied(m,Config(2,t,residual=0)):
            assert m.router.cfg["router_topk"]==2 and m.graph.out(torch.ones(1)).item()==0
            assert replay_threshold(m,prefix)["i_idx_c"].tolist()==expected
    assert core.coarse_match_thres==.1 and cfg["router_topk"]==1 and m.graph.out(torch.ones(1)).item()==1
    assert top_indices([.5,.7,.7,.3],2).tolist()==[1,2]
    assert top_indices([.4,.8],3).tolist()==[0,1] and len(top_indices([],2))==0
    assert len(set(x["effective"] for x in thresholds(0)))==1
    assert thresholds(.6)[-1]["effective"]==1

def test_real_router_changes_edges():
    cfg=dict(config("P3"),router_topk=1,halo_radius_coarse_grid=0)
    router=BlockRouter(cfg); masks=[torch.ones(8,8,dtype=torch.bool)]*2
    block=torch.tensor([[4.,3.,2.,1.],[3.,4.,1.,2.],[2.,1.,4.,3.],[1.,2.,3.,4.]])
    a=[torch.ones(4,dtype=torch.bool)]*2
    one=router(block,a,masks)[0];cfg["router_topk"]=2;two=router(block,a,masks)[0]
    assert len(two)>len(one) and torch.isin(one,two).all()
    assert torch.equal(select_mnn(torch.tensor([0.,0.]),torch.tensor([0,1]),1,2,0,4),torch.tensor([0]))

def test_ranking():
    def row(k,tp,md,ms,**kw):
        return dict(dict(key=str(k),stages=["A"],k=k,thr=.1,top_n=None,residual=1,complete=True,tp_auc10=tp,md_auc10=md,median_ms=ms),**kw)
    rows=[row(16,6,75,170),row(8,7,74.5,150),row(6,7,74.5,148),row(10,9,74,120),row(12,99,78,100,residual=0)]
    assert pick_b(rows,75)["k"]==6 and pick_c(rows,75)["k"]==6
    assert pick(rows,75,145) is None
    assert pareto(rows)=={"16","6","10"}
    assert pick_b([row(6,99,70,1),row(8,1,71,2)],75)["k"]==8
    assert pick([row(3,99,99,1,complete=False),row(8,12,80,2,oracle=True)],75) is None
