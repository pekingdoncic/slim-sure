"""Fixed-denominator v1 metrics with a compact, auditable source-grid ledger."""
import numpy as np
import torch
from experiments.lowtex_pro5000_hr_aug.evaluation.lowtex_metrics import sparse_rank, native_rank
from experiments.lowtex_pro5000_hr_aug.data.supervision_adapter import coarse_truth, project
from experiments.lowtex_pro5000_hr_aug.data.texture_adapter import energy
from experiments.lowtex_pro5000_hr_aug.models.block_router import block_ids, halo_membership, locate
from experiments.lowtex_pro5000_hr_aug.models.sparse_dual_softmax import dual_logp
from ..common import atomic_path


def metrics(d,model,threshold,plan,grid_path=None):
    gt = coarse_truth(d,model.cfg)
    n = len(gt["valid"])
    w = d["hw0_c"][1]
    v,legal = energy(d,"0")
    den = legal & gt["valid"]
    pool_rank = rank = margin = None
    top = route = halo = None
    if "keys" in d:
        key = d["keys"]
        rank,margin = sparse_rank(d["logp"],key,gt,n)
        pool_rank=rank
        if d["raw_top"] is not None:
            pre = dual_logp(d["base_scores"],key,n,n)
            pool_rank,_ = sparse_rank(pre,key,gt,n)
        all_i = torch.arange(n,device=v.device)
        route = d["route_pred"][block_ids(all_i,w),block_ids(gt["target"],w)]
        halo=halo_membership(d["route_pred"],all_i,gt["target"],d["hw0_c"],model.cfg["halo_radius_coarse_grid"])
        halo &= d["route_masks"][0].flatten() & d["route_masks"][1].flatten()[gt["target"]]
        if d["raw_top"] is not None:
            hit,at = locate(key,all_i*n+gt["target"])
            top = hit & (d["raw_top"]==at[:,None]).any(1)
    else:
        rank,margin = native_rank(d,gt,model.core.coarse_temperature.detach())
        pool_rank = rank
    parents = d["i_idx_c"]
    strict = torch.zeros_like(den)
    strict[parents[d["j_idx_c"]==gt["target"][parents]]] = True
    child = parents[d["m_idx_it"]]
    uv,good = project(d,d["fine_coord_0"].float(),rel=model.cfg["depth_relative_tolerance"],
                      absolute=model.cfg["depth_absolute_tolerance"])
    scale = uv.new_tensor(plan.scale)
    epe = ((uv-d["fine_coord_1"].float())/scale).norm(dim=-1)
    success = torch.zeros_like(den)
    target_inside = ((d["fine_coord_1"]>=0)&(d["fine_coord_1"]<uv.new_tensor([plan.rw,plan.rh]))).all(-1)
    good_match = good & target_inside & (epe<2)
    success[child[good_match]] = True
    any_child=torch.zeros_like(den)
    valid_child=torch.zeros_like(den)
    any_child[child]=True
    valid_child[child[good]]=True
    if grid_path is not None and halo is not None:
        ids = torch.where(den)[0]
        # Bit fields retain every outcome for each geometrically evaluable source cell.
        flags = ((v <= threshold).byte() | (halo.byte() << 1) | ((rank > 0).byte() << 2)
                 | ((rank == 1).byte() << 3) | (strict.byte() << 4) | (success.byte() << 5))
        with atomic_path(grid_path) as temp, temp.open("wb") as stream:
            np.savez_compressed(stream, source=ids.cpu().numpy().astype(np.int32),
                                target=gt["target"][ids].cpu().numpy().astype(np.int32),
                                flags=flags[ids].cpu().numpy(), threshold=np.float64(threshold))
    desc = d["feat0_c"][0].float().flatten(1).norm(dim=0)
    groups = {}
    for name,band in (("lt",v<=threshold),("other",v>threshold)):
        valid = den&band
        inpool = valid&(rank>0)
        pts = good & valid[child]
        m = valid&margin.isfinite()
        counts = dict(den=int(valid.sum()),in_pool=int(inpool.sum()),strict=int((valid&strict).sum()),
                      success=int((valid&success).sum()),valid_children=int(pts.sum()),
                      good_children=int((pts&good_match).sum()),epe_sum=float(epe[pts].sum()),
                      rank_sum=int(rank[valid].sum()),before_rank_sum=int(pool_rank[valid].sum()),
                      margin_sum=float(margin[m].sum()),margin_count=int(m.sum()),
                      norm_sum=float(desc[valid].sum()),competition_failure=int((inpool&~strict).sum()),
                      refinement_failure=int((valid&strict&valid_child&~success).sum()),
                      no_child_after_strict=int((valid&strict&~any_child).sum()),
                      no_valid_child_after_strict=int((valid&strict&any_child&~valid_child).sum()),pool_miss=int((valid&~inpool).sum()))
        for k in (1,5,10):
            counts[f"recall{k}_hits"] = int((inpool&(rank<=k)).sum())
        counts["before_recall1_hits"] = int((inpool&(pool_rank==1)).sum())
        if route is not None:
            counts["route_hits"] = int((valid&route).sum())
            counts["halo_hits"] = int((valid&halo).sum())
            counts["route_misses"] = int((valid&~route).sum())
            counts["truncated_gt"] = int((valid&halo&~inpool).sum())
        if top is not None:
            counts.update(top_hits=int((valid&top).sum()),top_out=int((valid&~top).sum()),
                          top_converted=int((valid&top&strict).sum()))
        groups[name] = counts
    return groups


