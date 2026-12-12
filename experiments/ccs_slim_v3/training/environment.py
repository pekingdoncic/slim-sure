import hashlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from experiments.ccs_slim_v2_diag.diag.context import real_data
from experiments.ccs_slim_v2_diag.diag.protocol import load_cohorts, pair_key
from experiments.ccs_slim_v2_diag.diag.bench import gpu_state
from experiments.lowtex_pro5000_hr_aug.data.dataset_adapter import manifest, TrainPool
from experiments.ccs_slim_v2.training.data import prepare
from experiments.lowtex_pro5000_hr_aug.utils.run_io import digest,read,sha,write
from .options import EXP,HISTORY,model_config,BUDGET


def deterministic():
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    cv2.setNumThreads(1)


def state_digest(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        h.update(k.encode())
        h.update(v.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def native_configs(run):
    from experiments.lowtex_pro5000_hr_aug.utils.run_io import config as legacy_config
    return {"p4_v2": dict(run["science"]["configs"]["p4_v2"]),
            "P3": legacy_config("P3"), "P1": legacy_config("P1")}


def native_baselines(run):
    from importlib import metadata, util
    from ..evaluation.kernel_registry import REGISTRY

    # The historical YAML and the installed Mamba/CUDA code are outside the v3 source manifest.
    kernels = read(REGISTRY)["kernels"]
    modules = {name.rsplit(".", 1)[0] for name in kernels}
    modules.update(("causal_conv1d_cuda", "selective_scan_cuda", "torch._C", "triton._C.libtriton"))
    files = {}
    for name in sorted(modules):
        spec = util.find_spec(name)
        if spec is None or not spec.origin:
            raise ValueError(f"unresolved native forward module: {name}")
        files[name] = sha(spec.origin)
    for name in ("selective_scan_cuda_oflex", "selective_scan_cuda_core"):
        spec = util.find_spec(name)
        files[name] = sha(spec.origin) if spec and spec.origin else None
    lib = Path(torch.__file__).parent/"lib"
    for name in ("libtorch_cuda.so", "libtorch_cpu.so", "libc10_cuda.so"):
        files[name] = sha(lib/name)
    packages = {p: metadata.version(p) for p in ("torch", "triton", "causal-conv1d", "mamba-ssm")}
    return dict(configs=native_configs(run), binaries_and_kernels=files, packages=packages)


def context(a, folder):
    from experiments.ccs_slim_v2.common import code_identity
    from experiments.ccs_slim_v2_diag.diag.protocol import sources
    deterministic()
    cohort_mode = "smoke" if a.mode=="smoke" else "full"
    rows,msha = load_cohorts(a.repo_root,cohort_mode)
    state,freeze = read(a.v2_report/"run.json"),read(a.v1_report/"model_freeze.json")
    diagnostic=read(a.diag_run_dir/"verification.json")
    if (read(a.v1_report/"progress.json")["run_id"],state["run_id"],diagnostic["run"])!=HISTORY:
        raise ValueError("unexpected historical runs")
    science = state["science"]
    if sha(a.weights)!=science["weights_sha"] or sha(a.repo_root/"utils/metrics.py")!=science["solver_sha"]:
        raise ValueError("official weights or solver differ from historical freeze")
    for f,h in science["calibrations"].items():
        if sha(a.v2_report/f)!=h: raise ValueError(f"calibration mismatch: {f}")
    for ledger in ("frozen","addendum"):
        for line in (EXP/"audit"/(ledger+".sha256")).read_text().splitlines():
            expected,file=line.split()
            if sha(EXP/file)!=expected: raise ValueError(f"frozen protocol mismatch: {file}")
    selected=read(a.v2_report/"selection.json")
    ck,chs={},{}
    for key in ("p4_v2","P1","P3"):
        spec=selected[key] if key in selected else freeze["models"][key]
        authority=state["identity"] if key in selected else freeze["identity"]
        if spec.get("identity",authority)!=authority:raise ValueError("historical checkpoint identity mismatch")
        ck[key]=Path(spec.get("path") or spec["checkpoint"])
        if not ck[key].is_file():
            outputs=a.repo_root/"experiments"
            ck[key]=(outputs/"ccs_slim_v2/outputs/medium"/HISTORY[1]/key if key in selected else outputs/"lowtex_pro5000_hr_aug/outputs/medium"/key/HISTORY[0])/"R1216/checkpoint_best.ckpt"
        chs[key]=sha(ck[key])
        if chs[key]!=spec["sha256"]:raise ValueError("checkpoint hash mismatch")
    files=real_data(a.data_root,a.texturepoor_root,rows)
    cache=EXP/".cache/index"
    prepare(a.data_root,cache)
    pool=TrainPool(a.data_root,cache,1024,model_config(a,"fixed8"))
    pool.row_at(0)
    visit=cache/"order_166_0.npy"
    expected=np.arange(pool.size,dtype=np.int32)
    np.random.default_rng([166,0]).shuffle(expected)
    if not np.array_equal(expected,np.load(visit,mmap_mode="r")):raise ValueError("visit order mismatch")
    patch=a.repo_root/"experiments/ccs_slim_v2_repro_audit"
    old93=patch/"reports/1029_pairs.csv"
    oldsha=(EXP/"audit/old_1029.sha256").read_text().split()[0]
    if sha(old93)!=oldsha:raise ValueError("frozen 1029 cohort changed")
    source_files=[f for sub in ("models","data","training","evaluation","scripts") for f in (EXP/sub).glob("*") if f.suffix in (".py",".sh")]
    code={str(f.relative_to(a.repo_root)):sha(f) for f in source_files if f.name not in ("summarize_results.py","comparisons.py")}
    upstream=digest([code_identity(a.repo_root),sources(a.repo_root),{p.name:sha(p) for p in (patch/"audit").glob("*.py")}])
    gpu=gpu_state()
    hardware=dict(uuid=str(torch.cuda.get_device_properties(0).uuid),name=torch.cuda.get_device_name(0),
                  driver=subprocess.check_output(["nvidia-smi","-i",a.gpu,"--query-gpu=driver_version","--format=csv,noheader"],text=True).strip(),
                  torch=str(torch.__version__),cuda=torch.version.cuda,python=sys.version,opencv=cv2.__version__,numpy=np.__version__,
                  opencv_binary=sha(next(Path(cv2.__file__).parent.glob("cv2*.so"))),alloc=os.getenv("PYTORCH_CUDA_ALLOC_CONF"),
                  cublas=os.getenv("CUBLAS_WORKSPACE_CONFIG"),threads=cv2.getNumThreads(),deterministic=True)
    base=dict(cohort=cohort_mode,manifest=msha,samples={d:[pair_key(r) for r in v] for d,v in rows.items()},
              data=digest(files),checkpoint=chs,weights=sha(a.weights),solver=science["solver_sha"],calibrations=science["calibrations"],
              forward=dict(precision="float16",seed=66,threshold=.1,top_n=None,rru_p4=2,active_long_side=1200,direction="0to1"),
              solver_protocol=[66,.5,.99999,1,"original_pixel","scene_equal",hardware["opencv_binary"]],
              code=code,upstream=upstream,hardware=hardware,
              protocol={f:sha(EXP/f) for f in ("protocol_frozen.md","configs/gate.yaml","protocol_addendum.md","configs/unified.yaml")})
    base["native_baselines"] = native_baselines(state)
    base["forward"]["fp16_kernel_sha"]=sha(EXP/"configs/fp16_kernels.json")
    ident=dict(base=base,mode=a.mode,groups={m:model_config(a,m) for m in a.models},updates=BUDGET[a.mode],old_1029=oldsha,
               visits=sha(visit),tables=sha(cache/"tables.json"),train_pool=sha(a.repo_root/"experiments/lowtex_pro5000_hr_aug/manifests/train_pool.json"),
               path={key:str(getattr(a,key)) for key in ("weights","repo_root","data_root","texturepoor_root","v1_report","v2_report","diag_run_dir")})
    identity=digest(ident)
    original_path=folder/"identity.json"
    if original_path.exists():
        original=read(original_path)
        if digest(original["details"])!=original["identity"]:
            raise ValueError("corrupt original run identity")
        if original["identity"]!=identity:
            import copy
            # Honor a checksummed, per-run engineering repair only. Data, forward, solver,
            # groups, sampling, budget and every other executable remain byte-for-byte bound.
            repair=read(folder/"execution_repair.json")
            old=original["details"]["base"]["code"]
            edited={k:dict(before=old.get(k),after=code.get(k)) for k in set(old)|set(code) if old.get(k)!=code.get(k)}
            permitted={"experiments/ccs_slim_v3/training/"+name for name in ("worker.py","train_v3.py","environment.py")}
            permitted.update("experiments/ccs_slim_v3/evaluation/"+name for name in ("development.py","kernel_registry.py"))
            permitted.update({"experiments/ccs_slim_v3/evaluation/baselines.py",
                              "experiments/ccs_slim_v3/training/vram_probe.py"})
            projection=copy.deepcopy(ident)
            projection["base"]["code"]=old
            if "native_baselines" not in original["details"]["base"]:
                if digest(projection["base"].pop("native_baselines")) != repair.get("native_baselines_sha"):
                    raise ValueError("unregistered native baseline configuration or runtime")
            if "fp16_kernel_sha" not in original["details"]["base"]["forward"]:
                if projection["base"]["forward"].pop("fp16_kernel_sha")!=repair.get("fp16_kernel_sha"):
                    raise ValueError("unregistered inference calibration")
            if (not edited or set(edited)-permitted or edited!=repair["files"] or repair["original"]!=original["identity"]
                    or digest(projection)!=original["identity"]):
                raise ValueError("incompatible code, inputs, configuration or checkpoint protocol")
            for name,expected in repair["evidence"].items():
                artifact=(folder/name).resolve()
                if folder.resolve() not in artifact.parents or sha(artifact)!=expected:
                    raise ValueError("missing or changed engineering repair evidence")
            write(folder/"execution_revisions"/(identity+".json"),dict(identity=identity,details=ident,repair=repair))
            write(folder/"active_execution.json",dict(identity=identity,details=ident,checkpoint_lineage=original["identity"]))
            identity=original["identity"]
    else:
        write(original_path,dict(identity=identity,details=ident))
    write(folder/"data_hashes.json",files)
    write(folder/"device_load.json",gpu)
    return SimpleNamespace(root=a.repo_root,data_root=a.data_root,texturepoor_root=a.texturepoor_root,weights=a.weights,run=state,freeze=freeze,
              checkpoints=ck,ck_sha=chs,cohorts=rows,allowed={d:set(map(pair_key,v)) for d,v in rows.items()},base=base,identity=identity,
              scope=cohort_mode,folder=folder,cache=cache,old93=old93)
