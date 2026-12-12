"""Load the released DF-SfM modules and bridge renamed Lightning infrastructure imports."""
from pathlib import Path
import importlib
import sys
import types
from common import BASE

def source_namespace(name,root):
    m=types.ModuleType(name)
    m.__path__=[str(root)]
    sys.modules[name]=m

def configure(work):
    import numpy as np
    if "bool" not in vars(np):
        np.bool=bool  # Original NumPy alias used only as the mask dtype by DF-SfM.
    software=BASE/"work/benchmark_assets/software"
    df=software/"pinned/dfsfm"
    sys.path.insert(0,str(work/"native_build/roi-extensions"))
    for p in sorted((software/"loc-env/lib").glob("python*/site-packages")):
        sys.path.append(str(p))
    source_namespace("src",df/"src")
    source_namespace("third_party",df/"third_party")
    source_namespace("third_party.Hierarchical_Localization",software/"pinned/df_Hierarchical_Localization")
    from pytorch_lightning import profilers
    from lightning_fabric.utilities import cloud_io
    from pytorch_lightning.utilities import rank_zero
    modern=types.ModuleType("pytorch_lightning.profiler")
    modern.BaseProfiler=profilers.Profiler
    aliases={"pytorch_lightning.utilities.cloud_io":cloud_io,
             "pytorch_lightning.utilities.distributed":rank_zero,
             "pytorch_lightning.profiler":modern}
    for name,m in aliases.items():
        try:importlib.import_module(name)
        except ModuleNotFoundError:sys.modules[name]=m
    return df
