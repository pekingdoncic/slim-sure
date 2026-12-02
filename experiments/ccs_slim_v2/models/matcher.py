"""Production matcher. Model construction always strictly loads the official checkpoint."""
import re
from contextlib import contextmanager
import torch
from torch.utils.checkpoint import checkpoint
from experiments.lowtex_pro5000_hr_aug.models.slim_wrapper import CCSMatcher as Original
from experiments.lowtex_pro5000_hr_aug.models.sparse_correlation import training_fine_logits
from experiments.lowtex_pro5000_hr_aug.losses.sparse_matching_loss import native_focal
from experiments.lowtex_pro5000_hr_aug.data.supervision_adapter import coarse_truth
from src.utils.supervision import spvs_intermediate, compute_supervision_fine
from .graph import BoundedGraph
from .upsample import BatchSafeUpsample


class EdgeBudgetError(RuntimeError):
    def __init__(self, pair, raw, unique, budget):
        self.record = dict(pair_id=str(pair), raw_edges=raw, deduplicated_edges=unique,
                           edges=0, budget=budget, action="abort_pair_and_run")
        super().__init__(str(self.record))


@contextmanager
def fine_rng(seed, device):
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        if device.type == "cuda":
            torch.cuda.manual_seed(seed)
        else:
            torch.random.default_generator.manual_seed(seed)
        yield


class CCSMatcher(Original):
    def __init__(self, cfg, weights):
        super().__init__(cfg, weights)
        self.core.refine_iters = cfg["refine_iters"]
        self.core.fine_upsample = BatchSafeUpsample(self.core.fine_upsample.scale)
        if cfg.get("lhg_max_delta") and self.graph is not None:
            self.graph = BoundedGraph(self.core.d_coarse, cfg)

    def sparse(self, d, features, gt, prob, rng, times=None):
        graph = isinstance(self.graph, BoundedGraph)
        if graph:
            self.graph.observe(self.training or self.core.capture_reliability)
        try:
            terms = super().sparse(d, features, gt, prob, rng, times)
        except RuntimeError as exc:
            match = re.fullmatch(r"BBR edges (\d+) exceed explicit budget (\d+) \(raw (\d+)\)", str(exc))
            if match is None:
                raise
            unique, budget, raw = map(int, match.groups())
            pair = d.get("audit_pair_id", d.get("row_id", "unknown"))
            if isinstance(pair, torch.Tensor):
                pair = pair.item()
            raise EdgeBudgetError(pair, raw, unique, budget) from exc
        if graph and self.graph.out.statistics is not None:
            d["route_stats"].update(self.graph.out.statistics)
        return terms

    # Native per-pair training from the PRO track, with device-local fine RNG.
    def pair_loss(self,d,features,injection,position):
        self.prime(d,features)
        with torch.autocast(device_type=features[0].device.type,enabled=False):
            gt = coarse_truth(d,self.cfg)
        device = features[0].device
        rng = torch.Generator(device=device).manual_seed(self.cfg["seed_fine"]+position)
        coarse_rng = torch.Generator(device=device).manual_seed(47591+position)
        route_rng = torch.Generator(device=device).manual_seed(92831+position)
        if self.router is not None:
            terms = self.sparse(d,features,gt,injection,route_rng)
            stats = d["route_stats"]
        else:
            a,b = [f[0].flatten(1).T for f in features[:2]]
            terms = dict(coarse=native_focal(a,b,d["mask0"].flatten(),d["mask1"].flatten(),gt["native_i"],
                       gt["native_j"],self.core.coarse_temperature,self.loss_fn,self.cfg["dense_loss_chunk"],coarse_rng))
            stats = {"coarse_positives":int(len(gt["native_i"])*self.loss_fn.coarse_percent)}
        i,j = gt["native_i"],gt["native_j"]
        cap = self.cfg["max_fine_train_matches"]
        idx = torch.randperm(len(i),generator=rng,device=device)[:cap].sort().values
        d.update(spv_b_ids=torch.zeros_like(i[idx]),spv_i_ids=i[idx],spv_j_ids=j[idx],dataset_name=["MegaDepth"])
        stats.update(fine_parents=len(idx),valid_geometry=len(gt["i"]),fine_positives=0,refine_positives=0)
        if len(idx):
            with torch.autocast(device_type=device.type,enabled=False):
                spvs_intermediate(d,self.native_cfg)
            if len(d["spv_b_ids_it"]):
                self.core._get_coarse_coord_train(d)
                window_size = int(d["coarse_scale"] / d["fine_scale"])
                windows = []
                for side in (0, 1):
                    scale = d["fine_scale"]
                    if f"scale{side}" in d:
                        scale = scale * d[f"scale{side}"][d["b_idx_c"]]
                    windows.append(self.core._extract_feat_window(
                        d[f"feat{side}_f"], d["b_idx_c"], d[f"coarse_coord_{side}"] / scale, window_size
                    ))
                d["sim_matrix_f"] = training_fine_logits(*windows, self.core.fine_temperature)
                prev = self.core.max_fine_matches
                try:
                    self.core.max_fine_matches = min(cap,prev)
                    with fine_rng(self.cfg["seed_fine"]+position,device):
                        self.core._get_fine_coord_train(d)
                    if self.checkpointing=="full":
                        # Keep checkpoint recomputation independent of the restored inference cap.
                        refine_inputs={k:d[k] for k in ("b_idx_it","scale0","scale1","fine_scale","intermediate_coord_0","intermediate_coord_1")}
                        def refine(fa,fb):
                            prior = self.core.max_fine_matches
                            try:
                                self.core.max_fine_matches = min(cap,prior)
                                local = dict(refine_inputs,feat0_f=fa,feat1_f=fb)
                                self.core._refinement(local)
                                return local["fine_coord_0"],local["fine_coord_1"],local["all_offset_1"]
                            finally:
                                self.core.max_fine_matches = prior
                        d["fine_coord_0"],d["fine_coord_1"],d["all_offset_1"] = checkpoint(
                            refine,d["feat0_f"],d["feat1_f"],use_reentrant=False)
                    else:
                        self.core._refinement(d)
                finally:
                    self.core.max_fine_matches = prev
                with torch.autocast(device_type=device.type,enabled=False):
                    compute_supervision_fine(d,self.native_cfg)
                    f = d["sim_matrix_f"].float()
                    d["conf_matrix_f"] = f.softmax(1)*f.softmax(2)
                    d["all_offset_1"] = d["all_offset_1"].float()
                    terms["fine"] = self.loss_fn.compute_fine_loss(d)
                    rf = self.loss_fn.compute_refine_loss(d)
                    if rf is not None:
                        terms["refine"] = rf
                stats.update(fine_positives=int(d["conf_matrix_f_gt"].sum()),refine_positives=int(d["correct_mask"].sum()))
        weights = dict(coarse=self.loss_fn.coarse_weight,fine=self.loss_fn.fine_weight,
                       refine=self.loss_fn.refine_weight,route=self.cfg["route_loss_weight"],rank=self.cfg["rank_loss_weight"])
        total = sum(v*weights[k] for k,v in terms.items())
        stats.update({k+"_loss":float(v.detach()) for k,v in terms.items()})
        return total,stats

