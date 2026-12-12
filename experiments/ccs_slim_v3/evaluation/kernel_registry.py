"""Replay the native Triton autotuner choices in FP16 evaluation across processes."""
import sys
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from experiments.ccs_slim_v2_diag.diag.protocol import read, write
from experiments.lowtex_pro5000_hr_aug.utils.run_io import lock

REGISTRY=Path(__file__).resolve().parents[1]/"configs/fp16_kernels.json"


def tuners():
    from triton.runtime.autotuner import Autotuner
    found={}
    for name,mod in tuple(sys.modules.items()):
        if not (name.startswith("src.backbone.") or name.startswith("mamba_ssm.ops.triton.")):continue
        for attr,obj in vars(mod).items():
            if isinstance(obj,Autotuner):
                key=obj.base_fn.__module__+"."+obj.base_fn.__name__
                found[key]=obj
    return found


class TrainingChoiceCache(dict):
    """Record a native BF16 selection at first use, including backward kernels."""
    def __init__(self, name, tuner, state, path):
        super().__init__()
        self.name, self.tuner, self.state, self.path = name, tuner, state, path

    def restore(self, key, config):
        choice = next((c for c in self.tuner.configs if c.all_kwargs()==config), None)
        if choice is None or (key in self and self[key].all_kwargs()!=config):
            raise ValueError(f"incompatible BF16 Triton choice: {self.name} {key}")
        if key not in self:
            dict.__setitem__(self,key,choice)
            self.state["kernels"].setdefault(self.name,[]).append(dict(key=list(key),config=config))

    def __setitem__(self, key, choice):
        self.restore(key,choice.all_kwargs())
        write(self.path,self.state)


@contextmanager
def training_kernels(path, lineage, saved=None):
    import torch, triton
    device = torch.cuda.get_device_properties(0)
    runtime = dict(lineage=lineage, gpu=str(device.uuid), capability=list(torch.cuda.get_device_capability()),
                   torch=str(torch.__version__), triton=triton.__version__)
    state = dict(runtime=runtime,kernels={})
    available = tuners()
    if not available:
        raise ValueError("no loaded native training tuners")
    tables = {name:TrainingChoiceCache(name,tuner,state,path) for name,tuner in available.items()}
    with lock(path.with_suffix(".lock")):
        for source in (read(path) if path.is_file() else None, saved):
            if source is None:
                continue
            if source["runtime"]!=runtime or not set(source["kernels"])<=set(tables):
                raise ValueError("BF16 replay runtime or kernel set differs from this worker")
            for name, rows in source["kernels"].items():
                for row in rows:
                    tables[name].restore(tuple(row["key"]),row["config"])
        previous = {name:tuner.cache for name,tuner in available.items()}
        try:
            for name,tuner in available.items():
                tuner.cache = tables[name]
            write(path,state)
            yield state
        finally:
            for name,tuner in available.items():
                tuner.cache = previous[name]


class RegisteredCache(dict):
    def __contains__(self,key):
        if not dict.__contains__(self,key):raise RuntimeError(f"unregistered FP16 Triton tuning signature {key}")
        return True


@lru_cache(maxsize=1)
def choices():
    import torch,triton
    r=read(REGISTRY)
    if r["torch"]!=str(torch.__version__) or r["triton"]!=triton.__version__:
        raise ValueError("FP16 kernel registry software mismatch")
    result=[]
    for name,tuner in tuners().items():
        if len(tuner.configs)<2:continue
        cache=RegisteredCache()
        for row in r["kernels"].get(name,[]):
            config=next((c for c in tuner.configs if c.all_kwargs()==row["config"]),None)
            if config is None:raise ValueError(f"unsupported registered configuration {name}")
            cache[tuple(row["key"])]=config
        result.append((tuner,cache))
    if not result or any(n not in tuners() for n in r["kernels"]):raise ValueError("incomplete loaded FP16 kernels")
    return result


@contextmanager
def frozen_kernels():
    saved=[]
    try:
        for tuner,table in choices():
            saved.append((tuner,tuner.cache));tuner.cache=table
        yield
    finally:
        for tuner,original in saved:tuner.cache=original
