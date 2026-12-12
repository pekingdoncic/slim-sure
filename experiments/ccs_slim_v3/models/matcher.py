from experiments.ccs_slim_v2.models.matcher import CCSMatcher
from .router import Router


class Matcher(CCSMatcher):
    def __init__(self, cfg, weights):
        super().__init__(cfg, weights)
        self.router = Router(self.cfg)

    def sparse(self, d, features, gt, prob, rng, times=None):
        self.router.pair_id = d.get("audit_pair_id", d.get("pair_id"))
        return super().sparse(d, features, gt, prob, rng, times)
