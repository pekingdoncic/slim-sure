"""Adapter to the frozen PRO and v2 implementations; coordinates exported in original pixels."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from .protocol import read,sha
from .sweep_k_thr import applied,top_indices


def load_model(ctx,name):
    from experiments.lowtex_pro5000_hr_aug.utils.run_io import config as legacy_config
    from experiments.lowtex_pro5000_hr_aug.models.slim_wrapper import CCSMatcher as Old
    from experiments.ccs_slim_v2.models.matcher import CCSMatcher as New
    if name in ("p3_v2","p4_v2"):
        cfg=dict(ctx.run["science"]["configs"][name])
        cls=New
        expected=ctx.run["identity"]
    else:
        cfg=legacy_config(name)
        cls=Old
        expected=ctx.freeze["identity"]
    ck=ctx.checkpoints[name]
    if sha(ck)!=ctx.ck_sha[name]:
        raise ValueError(f"{name} checkpoint hash mismatch")
    payload=torch.load(ck,map_location="cpu",weights_only=False)
    if payload["identity"]!=expected or payload["side"]!=1216:
        raise ValueError("checkpoint identity or resolution mismatch")
    from experiments.lowtex_pro5000_hr_aug.training.optimizer import seed_all
    seed_all(cfg["seed_model"])
    model=cls(cfg,ctx.weights).cuda().eval()
    model.load_state_dict(payload["model"],strict=True)
    return model


def load_pair(ctx,domain,r,geometry=True):
    from experiments.lowtex_pro5000_hr_aug.evaluation.datasets import load_record
    from experiments.lowtex_pro5000_hr_aug.evaluation.eval_hr import upload
    from .protocol import DOMAINS,TP_SCENES,pair_key
    if domain not in DOMAINS or pair_key(r) not in ctx.allowed[domain]:
        raise ValueError("pair outside registered development cohort")
    if domain=="tp" and any(Path(r[f"image{i}"]).parts[-4]!=str(r["scene"]) or str(r["scene"]) not in TP_SCENES for i in (0,1)):
        raise ValueError("invalid Texture-Poor development path")
    d,meta=load_record(ctx,DOMAINS[domain],"dev",r,1216,point_gt=(domain=="md" and geometry))
    return dict(upload(d),audit_pair_id=r["pair_id"]),meta


def confidence(d,live):
    ids=torch.as_tensor(live,device=d["m_idx_it"].device)
    if not len(ids):
        return np.empty(0,np.float32)
    m,i,j=(d[k][ids] for k in ("m_idx_it","i_idx_it","j_idx_it"))
    sim=d["sim_matrix_f"]
    pos=torch.arange(len(ids),device=ids.device)
    a=sim[m,i,:].float().softmax(1)[pos,j]
    b=sim[m,:,j].float().softmax(1)[pos,i]
    return (a*b).cpu().numpy()


def array(x):
    return x.detach().cpu().numpy()


def extract(d,meta):
    from experiments.lowtex_pro5000_hr_aug.evaluation.eval_hr import matched_original
    p,q,live=matched_original(d,meta["plans"],return_ids=True)
    return dict(p=p,q=q,score=confidence(d,live),live=live,
                ci=array(d["i_idx_c"]),cj=array(d["j_idx_c"]),
                fm=array(d["m_idx_it"])[live],fi=array(d["i_idx_it"])[live],fj=array(d["j_idx_it"])[live])


def compare(a,b):
    differences={}
    for key in ("p","q","score","live","ci","cj","fm","fi","fj"):
        x,y=a[key],b[key]
        if x.shape!=y.shape:
            differences[key]=dict(shapes=[x.shape,y.shape])
        elif key in ("p","q","score"):
            tolerance=1e-5 if key=="score" else 1e-3
            if not np.allclose(x,y,rtol=0,atol=tolerance):
                differences[key]=dict(max_abs=float(np.max(np.abs(x-y))))
        elif not np.array_equal(x,y):
            differences[key]=dict(mismatches=int((x!=y).sum()))
    return differences


def replay_threshold(model,prefix):
    from experiments.lowtex_pro5000_hr_aug.models.sparse_dual_softmax import select_mnn
    d=dict(prefix)
    n=d["mask0"].numel()
    chosen=select_mnn(d["logp"],d["keys"],n,n,model.core.coarse_match_thres,model.core.max_coarse_matches)
    edge=d["keys"][chosen].long()
    d.update(spv_b_ids=torch.zeros_like(edge),spv_i_ids=edge//n,spv_j_ids=edge%n)
    model.core._get_coarse_coord_train(d)
    model.core._fine_correlation(d)
    model.core._get_fine_coord_test(d)
    model.core._refinement(d)
    return d


def unfiltered_count(d):
    if "keys" not in d:
        return None
    from experiments.lowtex_pro5000_hr_aug.models.sparse_dual_softmax import select_mnn
    n=d["mask0"].numel()
    return select_mnn(d["logp"],d["keys"],n,n,0.,len(d["keys"])).numel()


def forward(model,batch,diagnostics,config=None,prefix=None):
    from contextlib import nullcontext
    with torch.no_grad(), torch.autocast("cuda",dtype=torch.float16), (applied(model,config) if config else nullcontext()):
        if prefix is not None:
            return replay_threshold(model,prefix)
        d=dict(batch)
        model(d,diagnostics=diagnostics)
        return d


def original_pose(meta,p,q):
    from experiments.lowtex_pro5000_hr_aug.evaluation.pose import pair_metrics
    return pair_metrics(meta,p,q)


def serialize_meta(meta):
    return dict(scene=str(meta["scene"]),pair_id=str(meta["pair_id"]),
                **{k:np.asarray(meta[k],float).tolist() for k in ("K0","K1","T_0to1")},
                wh=[[s.w,s.h] for s in meta["plans"]])


def restore_meta(data):
    return dict(data,plans=[SimpleNamespace(w=w,h=h) for w,h in data["wh"]])
