"""Run independent DF-SfM units in fresh child processes while reusing strictly CPU-only imports."""
import argparse
import os
from pathlib import Path
import runpy
import subprocess
import sys
import traceback

BASE = Path(__file__).resolve().parent
sys.path.insert(0,str(BASE))
from common import inside, read_json, rundir, safe_name
from server_guard import require_server

def normal_command(run, unit):
    return [sys.executable,"-u",str(BASE/"fixed8_df_refine.py"),"--run-id",run,"--unit",str(unit)]

def run_child(run, unit, req):
    os.chdir(unit)
    with (unit/"refinement_execution.log").open("a",buffering=1) as log:
        os.dup2(log.fileno(),1)
        os.dup2(log.fileno(),2)
        try:
            import torch
            from adapters.fixed8_formal import guard_gpu
            os.environ["CUDA_VISIBLE_DEVICES"]=req["shared_gpu_exception"]["device"]
            guard_gpu(req)
            command=normal_command(run,unit)
            if torch.cuda._is_in_bad_fork():
                os.execv(sys.executable,command)
            try:
                torch.cuda.mem_get_info()
            except RuntimeError:
                os.execv(sys.executable,command)
            print("Fresh CUDA child after single-thread CPU imports",os.getpid(),flush=True)
            sys.argv=[str(BASE/"fixed8_df_refine.py"),"--run-id",run,"--unit",str(unit)]
            runpy.run_path(sys.argv[0],run_name="__main__")
        except BaseException:
            traceback.print_exc()
            return 1
    return 0

def main():
    require_server()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",type=safe_name,required=True)
    p.add_argument("--units",type=Path,nargs="+",required=True)
    args=p.parse_args()
    if not 1<=len(args.units)<=8:
        raise ValueError("Invalid number of independent units")
    out=rundir(args.run_id)
    work=BASE/"work"/args.run_id
    req=read_json(out/"request.json")
    units=[inside(f) for f in args.units]
    if not req.get("formal_test_requested_by_user") or any(f.parent.parent!=work/"df_geometry/tp" for f in units):
        raise PermissionError("Invalid registered TP unit")
    modeled=[]
    for unit in units:
        if (unit/"refined_models.json").is_file():
            continue
        coarse=read_json(unit/"coarse_result.json")
        if coarse.get("model") and coarse["points3D"]:
            modeled.append(unit)
            continue
        with (unit/"refinement_execution.log").open("a") as log:
            subprocess.run(normal_command(args.run_id,unit),cwd=unit,
                           env={**os.environ,"CUDA_VISIBLE_DEVICES":""},stdout=log,stderr=subprocess.STDOUT,check=True)
    if not modeled:
        return
    units=modeled
    cache=work/"runtime/refine_cache"
    cache.mkdir(parents=True,exist_ok=True)
    for variable in ("TORCH_HOME","XDG_CACHE_HOME","MPLCONFIGDIR"):
        os.environ[variable]=str(cache)
    before=os.environ.get("PYTORCH_NVML_BASED_CUDA_CHECK")
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"]="1"
    from eval_pipelines.fixed8_refine_runtime import configure
    configure(work)
    import ray
    import torch
    if before is None:
        os.environ.pop("PYTORCH_NVML_BASED_CUDA_CHECK",None)
    else:
        os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"]=before
    for unit in units:
        if (unit/"refined_models.json").is_file():
            continue
        if torch.cuda.is_initialized() or len(list(Path("/proc/self/task").iterdir()))!=1:
            with (unit/"refinement_execution.log").open("a") as log:
                subprocess.run(normal_command(args.run_id,unit),cwd=unit,stdout=log,stderr=subprocess.STDOUT,check=True)
            continue
        sys.stdout.flush()
        sys.stderr.flush()
        child=os.fork()
        if child==0:
            status=run_child(args.run_id,unit,req)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(status)
        _,status=os.waitpid(child,0)
        if os.waitstatus_to_exitcode(status)!=0 or not (unit/"refined_models.json").is_file():
            raise RuntimeError(f"DF-SfM worker failed for {unit}. See refinement_execution.log")
        print("Certified unit",unit.parent.name,unit.name,flush=True)

if __name__=="__main__":
    main()
