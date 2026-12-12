import sys
from pathlib import Path
import torch
from experiments.ccs_slim_v3.training import worker
from experiments.lowtex_pro5000_hr_aug.utils.run_io import read,write
torch.backends.cudnn.deterministic=True
# Diagnose the raw gradient of the last RRU output layer before clipping at the first unfrozen step.
p=Path(sys.argv[1]);samples=[];orig=worker.TrainingMatcher.training_loss
def observed(self, data, prob):
    result=orig(self,data,prob)
    if int(data["position"][0])>=48:
        row=dict(position=data["position"].tolist(),loss=float(result[0].detach()),requires_grad=torch.is_grad_enabled())
        layer=self.core.recurrent_refine_unit.conv_offset[-1].weight
        def grad(g):
            row['gradient']=g.detach().float().cpu().flatten().tolist()
            return g
        if not samples:
            def record(g):
                samples[-1]["gradient"]=g.detach().float().cpu().flatten().tolist()
                return g
            layer.register_hook(record)
        samples.append(row)
    return result
worker.TrainingMatcher.training_loss=observed
with torch.jit.optimized_execution(False):
    rc=worker.main(p)
write(p.parent/'diag_gradients.json',samples)
sys.exit(rc)
