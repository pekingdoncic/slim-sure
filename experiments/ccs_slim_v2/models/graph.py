"""Apply the bounded v2 residual to the original graph's selected nodes."""
import torch
from torch import nn
from experiments.lowtex_pro5000_hr_aug.models.hypothesis_graph import HypothesisGraph


class BoundedOutput(nn.Linear):
    def __init__(self, width, limit):
        super().__init__(width, 1)
        self.limit = limit
        nn.init.zeros_(self.weight)
        nn.init.zeros_(self.bias)
        self.statistics = None

    def forward(self, nodes):
        delta = self.limit * torch.tanh(super().forward(nodes).float())
        if self.statistics is not None:
            magnitude = delta.detach().abs()
            self.statistics.update(delta_abs_sum=float(magnitude.sum(dtype=torch.float64)),
                                   delta_saturated=int((magnitude >= .95*self.limit).sum()),
                                   delta_count=magnitude.numel())
        return delta


class BoundedGraph(HypothesisGraph):
    def __init__(self, channels, cfg):
        super().__init__(channels, cfg)
        self.out = BoundedOutput(self.out.in_features, cfg["lhg_max_delta"])

    def observe(self, enabled):
        self.out.statistics = dict(delta_abs_sum=0., delta_saturated=0, delta_count=0) if enabled else None
