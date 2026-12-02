"""Only the CUDA-exclusive Conv-Mamba backbone is substituted in CPU network tests."""
import os
import sys
import types
from pathlib import Path
import pytest
import torch
from torch import nn
from torch.nn import functional as F

EXP=Path(__file__).resolve().parents[1]
for var,sub in (("XDG_CACHE_HOME","xdg"),("TRITON_CACHE_DIR","triton"),("MPLCONFIGDIR","mpl"),("TMPDIR","tmp")):
    os.environ[var]=str(EXP/".cache"/sub)
    (EXP/".cache"/sub).mkdir(parents=True,exist_ok=True)


class CPUBackbone(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        fine,_,coarse=cfg["DIMS"]
        self.stem=nn.Sequential(nn.Conv2d(1,fine,3,stride=2,padding=1),nn.BatchNorm2d(fine),nn.GELU())
        self.coarse=nn.Conv2d(fine,coarse,1)

    def forward(self,left,right):
        def one(x):
            fine=self.stem(x)
            return [fine,None,self.coarse(F.avg_pool2d(fine,4))]
        return one(left),one(right)


@pytest.fixture(scope="session")
def network(tmp_path_factory):
    assert os.environ.get("CUDA_VISIBLE_DEVICES")=="" and not torch.cuda.is_available()
    module=types.ModuleType("src.backbone")
    module.build_backbone=CPUBackbone
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules,"src.backbone",module)
        from src.slim import SLiM
        from configs.cfg_outdoor_test import get_cfg_defaults
        from experiments.ccs_slim_v2.models.matcher import CCSMatcher
        from experiments.ccs_slim_v2.common import config
        torch.manual_seed(66)
        weights=tmp_path_factory.mktemp("network")/"fixture.ckpt"
        torch.save({"state_dict":SLiM(get_cfg_defaults().MODEL).state_dict()},weights)
        def make(name):
            cfg=config(name)
            cfg["max_fine_train_matches"]=16
            model=CCSMatcher(cfg,weights)
            model.core.max_fine_matches=16
            model.core.max_coarse_matches=16
            return model
        yield make


@pytest.fixture(autouse=True,scope="session")
def cpu_threads():
    old=torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(old)
