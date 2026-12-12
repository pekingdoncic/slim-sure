import pytest
import torch
from experiments.ccs_slim_v3.training.options import EXP,options,model_config
from experiments.ccs_slim_v3.data.texture_dropout import Visits,parameters,lt_counts
from experiments.lowtex_pro5000_hr_aug.data.texture_adapter import threshold
from experiments.lowtex_pro5000_hr_aug.data.supervision_adapter import coarse_truth


def test_flat_input_noise_and_feather(device):
    from experiments.ccs_slim_v3.data.texture_dropout import apply_view
    x=torch.full((128,160),128,dtype=torch.uint8,device=device)
    p=dict(ellipses=[(.5,.5,.4,.3)],target=.30,a=.75,kernel=15,sigma=1.2,noise=926)
    y,mask=apply_view(x,p)
    diff=(x.float()-y.float()).abs()
    assert diff[mask].max()>0 and diff.max()<=4 and torch.equal(x[~mask],y[~mask])
    eroded=-torch.nn.functional.max_pool2d(-mask[None,None].float(),3,stride=1,padding=1)[0,0]
    edge=mask & (eroded==0)
    assert diff[edge].max()<=1 and diff[edge].mean()<diff[mask].mean()


@pytest.mark.parametrize("side",[1024,1216])
def test_real_visit_geometry_and_sobel(device,side):
    a=options([]);v=next(i for i in range(0,160,8) if 0 in parameters(266,i))
    configs=[model_config(a,g) for g in ("adaptive","adaptive_texdrop")]
    samples=[Visits(a.data_root,EXP/".cache/index",side,c,start=v,stop=v+1)[0] for c in configs]
    clean,changed=samples;assert clean["pair_id"]==changed["pair_id"] and changed["aug_trigger"]
    for k in ("K0","K1","T_0to1","T_1to0","depth0","depth1","valid_mask0","valid_mask1","mask0","mask1","scale0","scale1"):
        assert torch.equal(clean[k],changed[k])
    assert torch.equal(changed["clean_image0"],clean["image0"])
    for i in (0,1):
        valid=changed[f"valid_mask{i}"]
        assert torch.equal(clean[f"image{i}"][:,~valid],changed[f"image{i}"][:,~valid])
        assert max(int(valid.any(0).sum()),int(valid.any(1).sum()))==(1200 if side==1216 else 1024)
    assert (clean["image0"]!=changed["image0"]).any()
    tensors=[{k:(x if torch.is_tensor(x) else torch.tensor(x))[None].to(device) for k,x in b.items()} for b in samples]
    truths=[coarse_truth(b,c) for b,c in zip(tensors,configs)]
    for k in truths[0]:assert torch.equal(truths[0][k],truths[1][k])
    counts=[lt_counts(b,c,threshold(a.v2_report/"calibration",side)) for b,c in zip(tensors,configs)]
    assert counts[0]["den"]==counts[1]["den"] and counts[0]["before"]==counts[1]["before"]
    assert counts[1]["after"]-counts[1]["before"]==counts[1]["gained"]-counts[1]["lost"]
