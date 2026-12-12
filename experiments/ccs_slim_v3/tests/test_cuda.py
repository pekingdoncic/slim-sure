import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from experiments.ccs_slim_v2.common import config
from experiments.lowtex_pro5000_hr_aug.models.block_router import BlockRouter
from experiments.lowtex_pro5000_hr_aug.models.sparse_dual_softmax import dual_logp
from experiments.lowtex_pro5000_hr_aug.models.hypothesis_graph import row_z,top_table
from experiments.lowtex_pro5000_hr_aug.models.block_router import block_ids
from experiments.lowtex_pro5000_hr_aug.training.optimizer import freeze_phase,seed_all
from experiments.ccs_slim_v3.models.router import normalized_entropy,allocation,Router
from experiments.ccs_slim_v3.models.matcher import Matcher
from experiments.ccs_slim_v3.training.options import options,model_config
from experiments.ccs_slim_v3.data.texture_dropout import parameters,apply_view
from experiments.ccs_slim_v3.evaluation.audit import Audit


@pytest.mark.parametrize("edge", [[],[5],[0,1,1,5,10,13],[1,2,4,7,10,11]])
def test_sparse_reference(device,edge):
    for n0,n1 in ((4,4),(5,4)):
        ids=torch.tensor(edge,dtype=torch.long,device=device).unique(sorted=True)
        score=torch.randn(len(ids),device=device,requires_grad=True)
        out=dual_logp(score,ids,n0,n1)
        a=score.detach().clone().requires_grad_()
        dense=a.new_full((n0,n1),-torch.inf).index_put((ids//n1,ids%n1),a)
        # Empty padding rows and columns have no evaluation points; isolate their logsumexp.
        r=torch.where(dense.isfinite().any(1)[:,None],dense,0.).logsumexp(1)
        c=torch.where(dense.isfinite().any(0)[None,:],dense,0.).logsumexp(0)
        ref=2*a-r[ids//n1]-c[ids%n1]
        weight=torch.randn_like(a)
        torch.testing.assert_close(out,ref,atol=2e-6,rtol=2e-6)
        torch.testing.assert_close(torch.autograd.grad(out@weight,score)[0],torch.autograd.grad(ref@weight,a)[0],atol=2e-6,rtol=2e-6)
    repeated=torch.tensor([0,0],device=device)
    with pytest.raises(ValueError,match="duplicate"):dual_logp(torch.zeros(2,device=device),repeated,2,2)


def test_entropy_quota_and_padding(device):
    scores=torch.tensor([[0.,0.,0.],[8.,0.,0.],[0.,0.,0.],[0.,0.,0.]],device=device)
    ok=torch.tensor([[1,1,1],[1,1,1],[0,0,0],[0,1,0]],dtype=torch.bool,device=device)
    h=normalized_entropy(scores,ok)
    torch.testing.assert_close(h[[0,2,3]],h.new_tensor([1,0,0]))
    k,hi,n,t=allocation(h,ok,1,3,.35,"adaptive",0,"x",0)
    assert (n,t)==(3,1) and k.tolist()==[3,1,0,1] and hi.tolist()==[True,False,False,False]
    for d in (0,1):
        r=allocation(h,ok,1,3,.35,"random",1,"x",d)
        assert int(r[1].sum())==1 and torch.equal(r[0],allocation(h,ok,1,3,.35,"random",1,"x",d)[0])


def test_native_edges_injection(device):
    c=model_config(options([]),"fixed8",fixed=1)
    s=torch.tensor([[3.,0.],[0.,2.]],device=device)
    blocks=torch.ones(2,dtype=torch.bool,device=device)
    mask=torch.ones((4,8),dtype=torch.bool,device=device);mask[-1,-1]=False
    ours=Router(c);ours.capture=True
    args=(s,(blocks,blocks),(mask,mask))
    got=ours(*args);ref=BlockRouter(c)(*args)
    assert torch.equal(got[0],ref[0]) and torch.equal(got[3],ref[3])
    expected=[i*32+j for i in range(31) for j in range(31) if (j%8<=4 if i%8<4 else j%8>=3)]
    assert got[0].tolist()==expected and got[2]["d0_blocks"]==got[2]["d1_blocks"]==2
    gt=dict(i=torch.tensor([0],device=device),j=torch.tensor([7],device=device),reverse=torch.zeros(32,dtype=torch.bool,device=device),back=torch.zeros(32,dtype=torch.long,device=device))
    assert ours(*args,gt,1,True)[2]["injected_blocks"]==1
    with pytest.raises(ValueError):ours(*args,gt,1,False)


def test_texture_visit_replay(device):
    from experiments.lowtex_pro5000_hr_aug.data.texture_adapter import energy
    seed=266;records=[parameters(seed,i) for i in range(80)]
    assert any(not r for r in records)
    v=next(i for i,r in enumerate(records) if set(r)=={0,1})
    assert parameters(seed,v)==records[v] and records[v][0]!=records[v][1]
    yy,xx=torch.meshgrid(torch.arange(128,device=device),torch.arange(160,device=device),indexing="ij")
    pix=(((xx//3+yy//3)%2)*155+50).to(torch.uint8)
    im,mask=apply_view(pix,records[v][0])
    again,_=apply_view(pix,parameters(seed,v)[0])
    assert torch.equal(im,again) and .15<=float(mask.float().mean())<=.45 and torch.equal(im[~mask],pix[~mask])
    valid=torch.ones_like(pix,dtype=torch.bool)[None]
    def energies(x):
        return energy(dict(image0=x[None,None].float()/255,valid_mask0=valid,mask0=valid[:,::8,::8]),"0")[0]
    assert energies(im).mean()<energies(pix).mean()
    assert not model_config(options([]),"fixed8")["texdrop"] and not model_config(options([]),"adaptive")["texdrop"]


def test_conv_mamba_lhg_dual_and_rru(device):
    from experiments.ccs_slim_v2.tests.test_model import batch
    a=options([]);c=model_config(a,"adaptive")
    seed_all(66);m=Matcher(c,a.weights).to(device);m.checkpointing="full"
    b={k:v.to(device) for k,v in batch().items()}
    opt=torch.optim.AdamW(m.parameters(),lr=1e-4,foreach=False)
    bns=[x for x in m.core.feature_backbone.modules() if isinstance(x,torch.nn.modules.batchnorm._BatchNorm)]
    bn=[x.running_mean.clone() for x in bns]
    def grad(module):return any(p.grad is not None and torch.isfinite(p.grad).all() and bool(p.grad.abs().sum()) for p in module.parameters())
    torch.use_deterministic_algorithms(False)
    for step in (0,1):
        warm=freeze_phase(m,step,2)
        trace=Audit();deltas=[]
        hook=m.graph.out.register_forward_hook(lambda _,args,out:deltas.append(out.detach()))
        with trace.instrument(m):
            with torch.autocast("cuda",dtype=torch.bfloat16):loss,stats=m.training_loss(b,0.)
            trace.phase="backward"
            loss.backward()
        hook.remove()
        ops=trace.records()
        assert [(e["phase"],e["operation"]) for e in ops if e["operation"]=="full_dual_softmax"]==[("forward","full_dual_softmax")]
        assert len(deltas) and all(bool((d.abs()<=2).all()) for d in deltas)
        assert warm==(step==0) and grad(m.graph.out)
        if step==0:assert all(torch.count_nonzero(x)==0 for x in deltas) and not grad(m.core.feature_backbone)
        else:assert grad(m.graph.layers) and grad(m.ccfi) and grad(m.core.feature_backbone)
        assert all(torch.equal(x.running_mean,y) for x,y in zip(bns,bn))
        opt.step();opt.zero_grad(set_to_none=True)
    calls=[]
    torch.use_deterministic_algorithms(True)
    h=m.core.recurrent_refine_unit.register_forward_hook(lambda *unused:calls.append(1))
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
        m.eval();d=m(dict(b),diagnostics=True)
    h.remove()
    assert len(calls)==2
    key=d["keys"];n=d["mask0"].numel();row=(key//n).long();j=(key%n).long();w=d["mask0"].shape[-1]
    with torch.no_grad(),torch.autocast("cuda",dtype=torch.float16):
        blocks=m.features(b)[4][0]
    mix=row_z(d["base_scores"],row,n)+c["block_selection_weight"]*row_z(blocks[block_ids(row,w),block_ids(j,w)],row,n)
    assert torch.equal(d["raw_top"],top_table(mix,row,n,5))
    assert torch.equal(d["raw_top"],d["top"])
