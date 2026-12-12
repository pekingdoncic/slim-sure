from contextlib import contextmanager
import csv
import fcntl
import hashlib
import io
import json
import os
import re
import tempfile
import time
from pathlib import Path
from server_guard import BASE, require_server

ROOT = require_server()

def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def digest(obj):
    return hashlib.sha256(encoded(obj)).hexdigest()

def sha(path):
    if Path(path).absolute().is_relative_to(BASE): path=inside(path)
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def safe_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", value) or ".." in value:
        raise PermissionError("unsafe identifier")
    return value

def inside(path):
    path = Path(path).absolute()
    if ".." in path.parts or not path.is_relative_to(BASE) or path.resolve() != path:
        raise PermissionError(f"output path outside benchmark or redirected: {path}")
    return path

def read_json(path):
    if Path(path).absolute().is_relative_to(BASE): path=inside(path)
    with Path(path).open(encoding="utf8") as f:
        return json.load(f)

def config(name):
    import yaml
    return yaml.safe_load(inside(BASE / "configs" / (safe_name(name) + ".yaml")).read_text())

def atomic(path, data):
    path = inside(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", suffix=".partial", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data.encode("utf8") if isinstance(data,str) else data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)

def dump(path, obj):
    atomic(path, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n")

def table(path, rows, fields):
    rows = list(rows)
    keys = list(dict.fromkeys([*fields, *(k for row in rows for k in row)]))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, keys)
    writer.writeheader()
    writer.writerows(rows)
    atomic(path,stream.getvalue())

def locked(path):
    @contextmanager
    def acquire():
        p = inside(path)
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open("a+") as f:
            fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
    return acquire()

def rundir(run):
    return inside(BASE/"results"/safe_name(run))

def log(out, event, **fields):
    p = inside(out / "run.log")
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("a") as f:
        f.write(json.dumps(dict(utc=time.strftime("%FT%TZ",time.gmtime()),event=event,**fields),ensure_ascii=False,allow_nan=False)+"\n")

def sandbox_env(work):
    work = inside(work)
    env = dict(os.environ)
    env.pop("PYTHONPATH",None)
    env.pop("PYTHONHOME",None)
    for key, sub in {"TMPDIR":"tmp","XDG_CACHE_HOME":"xdg","TORCH_HOME":"torch","TRITON_CACHE_DIR":"triton",
                     "CUDA_CACHE_PATH":"cuda","TORCHINDUCTOR_CACHE_DIR":"inductor","MPLCONFIGDIR":"mpl",
                     "NUMBA_CACHE_DIR":"numba","TORCH_EXTENSIONS_DIR":"extensions","PYTHONPYCACHEPREFIX":"pycache"}.items():
        dest = inside(work/sub)
        dest.mkdir(parents=True,exist_ok=True)
        env[key] = str(dest)
    env.update(PYTHONDONTWRITEBYTECODE="1",PYTHONUNBUFFERED="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",
               CUDA_VISIBLE_DEVICES="",CUDA_DEVICE_ORDER="PCI_BUS_ID",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1",CUBLAS_WORKSPACE_CONFIG=":4096:8")
    return env
