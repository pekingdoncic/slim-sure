"""Bidirectional variable-K selection; edge expansion follows the frozen native BlockRouter."""
import hashlib
import math

import torch
from experiments.lowtex_pro5000_hr_aug.models.block_router import BlockRouter, block_ids, gt_blocks, halo_membership, locate


def normalized_entropy(logits, allowed):
    count = allowed.sum(1)
    safe = logits.float().masked_fill(~allowed, -torch.inf)
    safe = torch.where(count[:, None] > 0, safe, 0.)
    p = safe.softmax(1)
    entropy = -(p * p.clamp_min(1e-30).log()).sum(1)
    return torch.where(count > 1, entropy / count.clamp_min(2).float().log(), 0.).clamp(0, 1)


def allocation(entropy, allowed, low, high, fraction, policy, seed, pair_id, direction):
    count = allowed.sum(1)
    eligible = torch.where(count > 0)[0]
    n_high = math.floor(len(eligible) * fraction + .5) if low != high else 0
    if policy == "random" and n_high:
        key = f"{seed}/{pair_id}/{direction}".encode()
        value = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
        generator = torch.Generator(device=allowed.device).manual_seed(value)
        order = torch.randperm(len(eligible), generator=generator, device=allowed.device)
    else:
        order = torch.argsort(entropy[eligible], descending=True, stable=True) if n_high else eligible[:0]
    high_mask = torch.zeros_like(count, dtype=torch.bool)
    high_mask[eligible[order[:n_high]]] = True
    budgets = torch.minimum(count, torch.where(high_mask, high, low))
    return budgets, high_mask, len(eligible), n_high


def direction_topk(logits, allowed, budgets, dim, low, high):
    # Keep both original topk dimensions and native tie handling for fixed K.
    result = torch.zeros_like(allowed)
    values = logits.masked_fill(~allowed, -torch.inf)
    k = min(high, logits.shape[dim])
    ids = values.topk(k, dim=dim).indices
    rank = torch.arange(k, device=ids.device)
    keep = rank[None, :] < budgets[:, None] if dim == 1 else rank[:, None] < budgets[None, :]
    result.scatter_(dim, ids, keep)
    if low != high and low:
        # topk ties for K_low may differ from the prefix of K_high in native torch.
        small = torch.zeros_like(result)
        small.scatter_(dim, values.topk(min(low, logits.shape[dim]), dim=dim).indices, True)
        choose = (budgets <= low) & (budgets > 0)
        result = torch.where(choose[:, None] if dim == 1 else choose[None, :], small, result)
    return result & allowed


class Router(BlockRouter):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.capture = False
        self.trace = {}
        self.pair_id = None

    @torch.no_grad()
    def __call__(self, scores, masks, coarse_masks, gt=None, injection=0., training=False, generator=None):
        if not training and injection:
            raise ValueError("GT injection during evaluation")
        a, b = masks
        m0, m1 = coarse_masks
        h, w = m0.shape
        nb = len(b)
        allowed = a[:, None] & b[None, :]
        cfg = self.cfg
        low, high = cfg["k_low"], cfg["k_high"]
        native_temp = cfg["context_temperature"]
        scaled = scores.detach()
        if cfg.get("route_temperature") is not None:
            scaled = scaled * (native_temp / cfg["route_temperature"])
        predicted = torch.zeros_like(allowed)
        alloc_stats = {}
        self.trace = {}
        directions = (1, 0) if cfg["bidirectional_routing"] else (1,)
        for direction, dim in enumerate(directions):
            legal = allowed if dim == 1 else allowed.T
            values = scaled if dim == 1 else scaled.T
            entropy = normalized_entropy(values, legal) if low != high or self.capture else values.new_zeros(len(legal))
            budget, high_mask, eligible, n_high = allocation(entropy, legal, low, high, cfg["high_entropy_ratio"],
                              cfg["route_policy"], cfg.get("route_seed", 0), self.pair_id, direction)
            selected = direction_topk(scores.detach(), allowed, budget, dim, low, high)
            predicted |= selected
            alloc_stats.update({f"d{direction}_eligible": eligible, f"d{direction}_high": n_high,
                                f"d{direction}_blocks": int(selected.sum()), f"d{direction}_all_sources": len(legal)})
            if self.capture:
                self.trace[direction] = dict(entropy=entropy, budget=budget, high=high_mask, selected=selected)
        chosen = predicted.clone()
        truth = gt_blocks(gt,w,nb) if gt is not None else torch.empty(0,dtype=torch.long,device=a.device)
        missing = truth[~predicted.flatten()[truth]]
        if training and injection and missing.numel():
            add = missing[torch.rand(len(missing),device=a.device,generator=generator)<injection]
            chosen.view(-1)[add] = True
        else:
            add = missing[:0]
        halo = int(self.cfg["halo_radius_coarse_grid"])
        if not 0<=halo<=4:
            raise ValueError("halo must be bounded by one block")
        def offsets(radius):
            t = torch.arange(-radius,4+radius,device=a.device)
            y,x = torch.meshgrid(t,t,indexing="ij")
            return y.flatten(),x.flatten()
        def expand(block,delta,mask):
            y = (block[:,None]//(w//4))*4+delta[0]
            x = (block[:,None]%(w//4))*4+delta[1]
            index = (y*w+x).clamp(0,h*w-1)
            valid = (y>=0)&(x>=0)&(y<h)&(x<w)&mask.flatten()[index]
            return index,valid
        edges = []
        pre = 0
        src_delta,dst_delta = offsets(0),offsets(halo)
        for pairs in chosen.nonzero().split(self.cfg["route_block_chunk"]):
            src,src_ok = expand(pairs[:,0],src_delta,m0)
            dst,dst_ok = expand(pairs[:,1],dst_delta,m1)
            valid = src_ok[:,:,None]&dst_ok[:,None,:]
            keys = (src[:,:,None]*(h*w)+dst[:,None,:])[valid]
            pre += len(keys)
            edges.append(keys.to(torch.int32))
        keys = torch.cat(edges).unique(sorted=True) if edges else torch.empty(0,dtype=torch.int32,device=a.device)
        total = len(keys)
        budget = self.cfg["edge_budget_per_pair"]
        if total>budget:
            if self.cfg["edge_budget_policy"] != "truncate":
                raise RuntimeError(f"BBR edges {total} exceed explicit budget {budget} (raw {pre})")
            # Round-robin over source rows; deterministic target-ID order within each row.
            row = keys//(h*w)
            counts = torch.bincount(row.long(),minlength=h*w)
            local = torch.arange(total,device=a.device)-(counts.cumsum(0)-counts)[row.long()]
            keys = keys[local.argsort(stable=True)[:budget]].sort().values
        stats = dict(raw_edges=pre,deduplicated_edges=total,edges=len(keys),truncated=total-len(keys),
                     gt_blocks=len(truth),injected_blocks=len(add),missing_blocks=len(missing))
        stats.update(alloc_stats, predicted_union_blocks=int(predicted.sum()), post_injection_blocks=int(chosen.sum()))
        if self.capture:
            self.trace.update(predicted=predicted, chosen=chosen)
        if gt is not None:
            i,j = gt["i"],gt["j"]
            src_block = block_ids(i,w)
            cover = halo_membership(predicted,i,j,(h,w),halo)
            supplied = halo_membership(chosen,i,j,(h,w),halo)
            valid_end = m0.flatten()[i]&m1.flatten()[j]
            retained,_ = locate(keys,i*(h*w)+j)
            route = predicted[src_block,block_ids(j,w)]
            stats.update(route_hits=int(route.sum()),predicted_halo_hits=int((cover&valid_end).sum()),
                         route_den=len(i),retained_gt=int(retained.sum()),
                         truncated_gt=int((supplied&valid_end&~retained).sum()))
        return keys,truth,stats,predicted
