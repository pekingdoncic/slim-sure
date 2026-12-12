import torch
from torch.utils.checkpoint import checkpoint
from experiments.ccs_slim_v3.training.worker import TrainingMatcher
from experiments.ccs_slim_v3.training.options import options,model_config
from experiments.lowtex_pro5000_hr_aug.training.optimizer import seed_all


def test_native_rru_saved_activations_match_recompute(device):
    a=options([]);seed_all(66);m=TrainingMatcher(model_config(a,"fixed8"),a.weights).cuda()
    core=m.core;core.max_fine_matches=8
    rr=core.recurrent_refine_unit
    f0,f1=[torch.randn(1,48,32,32,device=device,requires_grad=True) for _ in range(2)]
    coords=torch.tensor([[8.,8.],[12.,16.],[19.,10.],[22.,23.]],device=device)
    def refined(left,right):
        d=dict(feat0_f=left,feat1_f=right,b_idx_it=torch.zeros(len(coords),device=device,dtype=torch.long),
               fine_scale=1,scale0=torch.ones(1,2,device=device),scale1=torch.ones(1,2,device=device),
               intermediate_coord_0=coords,intermediate_coord_1=coords+.25)
        core._refinement(d)
        return d["all_offset_1"]
    grad_mode=torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        # Warm the supported recomputation path before comparing it to retained activations.
        with torch.autocast("cuda",dtype=torch.bfloat16):
            for _ in range(2):refined(f0,f1)
            x=refined(f0,f1);y=checkpoint(refined,f0,f1,use_reentrant=False)
        assert x.shape[0]==y.shape[0]==2
        torch.testing.assert_close(x,y,rtol=0,atol=0)
        w=torch.randn_like(x)
        inputs=(f0,f1,next(rr.parameters()))
        dx=torch.autograd.grad((x*w).sum(),inputs);dy=torch.autograd.grad((y*w).sum(),inputs)
        for left,right in zip(dx,dy):
            assert torch.isfinite(left).all() and torch.isfinite(right).all()
            torch.testing.assert_close(left,right,rtol=1e-3,atol=2e-4)
    finally:torch.use_deterministic_algorithms(grad_mode)
