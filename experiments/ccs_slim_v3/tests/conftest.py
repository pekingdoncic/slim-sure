import os
from pathlib import Path
import pytest
root=Path(__file__).resolve().parents[1]
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
os.environ.setdefault("OMP_NUM_THREADS","1")
for k,v in {"TMPDIR":"tmp","XDG_CACHE_HOME":"xdg","TRITON_CACHE_DIR":"triton","CUDA_CACHE_PATH":"cuda","MPLCONFIGDIR":"mpl",
            "TORCH_HOME":"torch","TORCH_EXTENSIONS_DIR":"extensions","TORCHINDUCTOR_CACHE_DIR":"inductor"}.items():
    dest=root/".cache"/v
    dest.mkdir(parents=True,exist_ok=True)
    os.environ[k]=str(dest)


@pytest.fixture(scope="session",autouse=True)
def device():
    import torch
    from experiments.ccs_slim_v3.training.environment import deterministic
    assert torch.cuda.is_available()
    deterministic()
    torch.set_num_threads(1)
    return torch.device("cuda")
