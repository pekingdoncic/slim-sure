import numpy as np
import pytest
import torch
from experiments.ccs_slim_v2.common import BUDGET,config,models
from experiments.ccs_slim_v2.models.graph import BoundedGraph
from experiments.lowtex_pro5000_hr_aug.models.block_router import BlockRouter
from experiments.lowtex_pro5000_hr_aug.models.sparse_dual_softmax import dual_logp,select_mnn
from experiments.lowtex_pro5000_hr_aug.models.sparse_correlation import edge_logits
from experiments.lowtex_pro5000_hr_aug.training.optimizer import freeze_phase
from experiments.lowtex_pro5000_hr_aug.data.pad32_adapter import prepare
from experiments.lowtex_pro5000_hr_aug.data.supervision_adapter import project
from experiments.lowtex_pro5000_hr_aug.evaluation.pose import auc


def batch():
    rng=np.random.default_rng(18)
    im=rng.integers(0,255,(64,64),dtype=np.uint8)
    cam=np.array([[50.,0.,31.5],[0.,50.,31.5],[0.,0.,1.]])
    d,_=prepare([im,im],[cam,cam],64,[np.ones_like(im)]*2,valid_1216=1200)
    d={k:v[None] for k,v in d.items()}
    return dict(d,T_0to1=torch.eye(4)[None],T_1to0=torch.eye(4)[None],position=torch.tensor([0]),row_id=torch.tensor([29]))


def test_controls():
    a,b=config("p3_v2"),config("p3_route_ctrl")
    assert {k for k in a if a[k]!=b[k]}=={"model","route_loss_weight"}
    assert a["route_loss_weight"]==.4 and b["route_loss_weight"]==.1
    assert a["router_topk"]==16 and a["refine_iters"]==2 and not a["norm_filter"]
    assert a["graph_chunk_size"]==4096 and a["route_block_chunk"]==256
    assert config("p2")["refine_iters"]==4 and config("p4_v2")["rank_loss_weight"]==.05
    assert models("all")==["p0","p1","p2","p3_v2","p4_v2"]
    assert [sum(x)*16 for x in BUDGET.values()]==[320,32000,128000,256000]


def test_sparse_masked_dense_gradient_and_ties():
    torch.manual_seed(17)
    cfg=config("p3_v2")
    ma=torch.ones(8,8,dtype=torch.bool); mb=ma.clone()
    ma[1]=False; mb[:,3]=False
    blocks=torch.ones(4,4)
    bm=[torch.ones(4,dtype=torch.bool)]*2
    keys,_,stats,_=BlockRouter(cfg)(blocks,bm,(ma,mb))
    assert stats["raw_edges"]>stats["deduplicated_edges"]==stats["edges"]==len(keys.unique())
    assert torch.all(keys[1:]>keys[:-1])
    a,b=(torch.randn(64,5,requires_grad=True) for _ in range(2))
    # Equal descriptors create ties while leaving both feature gradients observable.
    with torch.no_grad(): b[1].copy_(b[0])
    temp=torch.tensor(.7,requires_grad=True)
    logits=edge_logits(a,b,keys,temp,13)
    lp=dual_logp(logits,keys,64,64)
    i,j=(keys//64).long(),(keys%64).long()
    dense=a@b.T/(5*(temp+1e-8))
    mask=torch.zeros_like(dense,dtype=torch.bool); mask[i,j]=True
    assert torch.equal(mask,ma.flatten()[:,None]&mb.flatten()[None,:])
    masked=dense.masked_fill(~mask,-torch.inf)
    # Empty rows/cols have no contributing edge; finite substitutes avoid NaN in reference backward.
    rr=masked.masked_fill(~mask.any(1)[:,None],0).log_softmax(1)
    cc=masked.masked_fill(~mask.any(0)[None,:],0).log_softmax(0)
    ref=(rr+cc)[i,j]
    torch.testing.assert_close(lp,ref,atol=3e-6,rtol=1e-5)
    v=torch.randn_like(lp)
    sg=torch.autograd.grad(lp,(a,b,temp),v)
    dg=torch.autograd.grad(ref,(a,b,temp),v)
    for x,y in zip(sg,dg):
        torch.testing.assert_close(x,y,rtol=1e-4,atol=3e-5)
    tied=torch.zeros(4)
    assert select_mnn(tied,torch.tensor([0,1,3,4]),2,3,0,10).tolist()==[0]
    with pytest.raises(ValueError,match="duplicate"):
        dual_logp(tied,torch.tensor([0,0,1,2]),2,2)
    other=BlockRouter(dict(cfg,route_block_chunk=1))(blocks,bm,(ma,mb))
    torch.testing.assert_close(keys,other[0])
    assert not dual_logp(tied[:0],keys[:0],64,64).numel()


@pytest.mark.parametrize("limit",[1.5,2.])
def test_graph_bounded_selected_statistics_and_chunk(limit):
    torch.manual_seed(17)
    cfg=config("p4_v2",c=limit)
    graph=BoundedGraph(7,cfg).eval()
    a,b=[torch.randn(16,7) for _ in range(2)]
    keys=torch.arange(256,dtype=torch.int32)
    scores=torch.randn(256)
    def call(k=keys,x=scores):
        graph.observe(True)
        return graph(a,b,k,x,torch.zeros(1,1),(4,4))
    identity,_,tbl,_=call()
    assert torch.equal(identity,scores)
    assert graph.out.statistics==dict(delta_abs_sum=0.,delta_saturated=0,delta_count=80)
    with torch.no_grad(): graph.out.bias.fill_(8)
    u,_,tbl,_=call()
    touched=torch.zeros_like(scores,dtype=torch.bool); touched[tbl.flatten()]=True
    torch.testing.assert_close(u[~touched],scores[~touched])
    torch.testing.assert_close((u-scores)[touched],torch.full((80,),limit*np.tanh(8)),rtol=1e-5,atol=1e-6)
    assert graph.out.statistics["delta_saturated"]==graph.out.statistics["delta_count"]==80
    graph.cfg["graph_chunk_size"]=3
    torch.testing.assert_close(call()[0],u)
    assert call(keys[:0],scores[:0])[0].numel()==0 and graph.out.statistics["delta_count"]==0


def nonzero(g):
    return g is not None and g.isfinite().all() and g.abs().sum()>0


def test_residual_two_step_gradient_to_ccfi_and_inputs(network):
    torch.manual_seed(23)
    model=network("p4_v2")
    data=batch()
    model.train()
    def residual():
        data["image0"]=data["image0"].detach().requires_grad_()
        features=model.features(data)
        model.sparse(data,features,None,0,None)
        ids=data["top"]; ix=ids[ids>=0]
        return (data["updated_scores"]-data["base_scores"])[ix].mean()
    residual().backward()
    assert nonzero(model.graph.out.weight.grad)
    assert not nonzero(model.graph.layers[0][0].weight.grad)
    assert not nonzero(model.ccfi.query.weight.grad)
    with torch.no_grad():
        model.graph.out.weight.add_(model.graph.out.weight.grad,alpha=-.05)
    model.zero_grad(set_to_none=True)
    residual().backward()
    for v in (model.graph.layers[0][0].weight,model.graph.src.weight,model.ccfi.query.weight,
              model.ccfi.out.weight,data["image0"]):
        assert nonzero(v.grad)


@pytest.mark.parametrize("name",["p3_v2","p4_v2"])
def test_native_rru_steps_supervision_and_unfrozen_backbone(network,name):
    torch.manual_seed(24)
    model=network(name)
    bn=model.core.feature_backbone.stem[1]
    mean=bn.running_mean.clone()
    calls=[]; supervised=[]
    hook=model.core.recurrent_refine_unit.register_forward_hook(lambda *args:calls.append(1))
    orig=model.loss_fn.compute_refine_loss
    def observe(d):
        supervised.append(d["all_offset_1"].shape[0])
        return orig(d)
    model.loss_fn.compute_refine_loss=observe
    for step,warm in ((0,True),(3,False)):
        model.eval(); model.train()
        assert freeze_phase(model,step,20)==warm
        assert not bn.training and bn.weight.requires_grad==(not warm)
        before=len(calls)
        total,stats=model.training_loss(batch(),.7)
        assert torch.isfinite(total) and len(calls)-before==2 and supervised[-1]==2
        total.backward()
        assert bool(nonzero(model.core.feature_backbone.coarse.weight.grad))==(not warm)
        assert nonzero(model.core.recurrent_refine_unit.conv_offset[3].weight.grad)
        model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.eval()
        before=len(calls)
        d=model(batch(),diagnostics=True)
    assert len(calls)-before==2 and d["all_offset_1"].shape[0]==2
    assert d["route_stats"]["injected_blocks"]==0 and d["route_stats"].get("injected_hypotheses",0)==0
    torch.testing.assert_close(bn.running_mean,mean)
    hook.remove()


def test_edge_overflow_identifies_pair(network):
    model=network("p3_v2").eval()
    model.cfg["edge_budget_per_pair"]=5
    with pytest.raises(RuntimeError,match="dev-f") as info:
        model(dict(batch(),audit_pair_id="dev-f"))
    r=info.value.record
    assert r["edges"]==0 and r["raw_edges"]>=r["deduplicated_edges"]>5


@pytest.mark.parametrize("side,active",[(1024,1024),(1216,1200)])
@pytest.mark.parametrize("shape",[(57,99),(93,47)])
def test_canvas_camera_and_backprojection(side,active,shape):
    image=np.ones(shape,np.uint8)
    K=np.array([[72.,0.,22.],[0.,68.,18.],[0.,0.,1.]])
    d,plans=prepare([image,image],[K,K],side,[image,image],valid_1216=1200)
    p=plans[0]
    assert (p.side,max(p.rh,p.rw))==(side,active)
    assert d["valid_mask0"].sum()==p.rh*p.rw and d["depth0"][~d["valid_mask0"]].sum()==0
    assert torch.equal(d["mask0"],d["valid_mask0"][::8,::8])
    xy=np.array([[10.,20.],[30.25,25.5]])
    np.testing.assert_allclose(p.to_original(p.to_network(xy)),xy)
    ray=np.linalg.solve(K,np.c_[xy,np.ones(2)].T)
    np.testing.assert_allclose((p.intrinsics(K)@ray).T[:,:2],p.to_network(xy))
    d={k:v[None] for k,v in d.items()};d["T_0to1"]=torch.eye(4)[None]
    point=torch.tensor(p.to_network(xy),dtype=torch.float32)
    uv,visible=project(d,point)
    assert visible.all()
    torch.testing.assert_close(uv,point)
    assert auc([0.,None])["auc@10"]==50.


def test_nonconstant_graph_chunk_forward_and_backward_equivalence():
    torch.manual_seed(51)
    graph=BoundedGraph(9,config("p4_v2")).train()
    with torch.no_grad():
        graph.out.weight.normal_(std=.12)
    a,b=[torch.randn(32,9,requires_grad=True) for _ in range(2)]
    n=32
    keys=torch.tensor([i*n+j for i in range(n) for j in range(n) if (i+2*j)%5<2],dtype=torch.int32)
    scores=torch.randn(len(keys),requires_grad=True)
    block=torch.randn(2,2,requires_grad=True)
    weights=torch.randn_like(scores)
    def call(chunk):
        graph.cfg["graph_chunk_size"]=chunk
        out,raw,table,_=graph(a,b,keys,scores,block,(4,8))
        grad=torch.autograd.grad(out@weights,(a,b,scores,block,graph.layers[0][0].weight))
        assert (out-scores).detach().std()>.01
        return out,raw,table,*grad
    broad=call(4096)
    for x,y in zip(broad,call(7)):
        torch.testing.assert_close(x,y,atol=3e-5,rtol=3e-5)


def test_route_control_same_initialized_parameters(network):
    torch.manual_seed(66); main=network("p3_v2")
    torch.manual_seed(66); ctrl=network("p3_route_ctrl")
    assert main.state_dict().keys()==ctrl.state_dict().keys()
    for k,v in main.state_dict().items():
        torch.testing.assert_close(v,ctrl.state_dict()[k],atol=0,rtol=0)


def test_written_grid_ledger_reconstructs_production_fixed_denominators(network,tmp_path):
    from experiments.ccs_slim_v2.evaluation.grid import metrics
    from experiments.lowtex_pro5000_hr_aug.data.texture_adapter import energy
    from experiments.lowtex_pro5000_hr_aug.data.pad32_adapter import ResizePlan
    model=network("p4_v2").eval()
    with torch.no_grad():
        d=model(batch(),diagnostics=True)
        threshold=float(energy(d,"0")[0].median())
        grid=tmp_path/"grids/pair.npz"
        counts=metrics(d,model,threshold,ResizePlan.make((64,64),64),grid)
    with np.load(grid) as z:
        flags=z["flags"]
        assert len(z["source"])==64 and np.array_equal(z["source"],z["target"])
        for name,band in (("lt",True),("other",False)):
            selected=(flags&1).astype(bool)==band
            assert counts[name]["den"]==selected.sum()
            for key,bit in (("halo_hits",1),("in_pool",2),("recall1_hits",3),("strict",4),("success",5)):
                assert counts[name][key]==(((flags & (1<<bit))!=0)&selected).sum()


@pytest.mark.parametrize("images_per_launch", [2, 5, 10])
def test_fine_upsample_chunks_match_native_outputs_and_gradients(network, images_per_launch):
    from src.utils.misc import Upsample
    from experiments.ccs_slim_v2.models.upsample import BatchSafeUpsample

    layer = network("p3_v2").core.fine_upsample
    assert isinstance(layer, BatchSafeUpsample)
    left, right = [torch.randn(5, 3, 4, 7, dtype=torch.float64).transpose(-1, -2).requires_grad_()
                   for _ in range(2)]
    layer.max_output_elements = images_per_launch * 3 * 8 * 14
    expected = Upsample(layer.scale)(left, right)
    actual = layer(left, right)
    gradients = tuple(torch.randn_like(x) for x in expected)
    for a, e in zip(actual, expected):
        torch.testing.assert_close(a, e, rtol=0, atol=0)
    reference = torch.autograd.grad(expected, (left, right), gradients)
    tested = torch.autograd.grad(actual, (left, right), gradients)
    for a, e in zip(tested, reference):
        torch.testing.assert_close(a, e, rtol=1e-12, atol=1e-12)
