import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server_guard import require_server
require_server()
import argparse
import json
import shutil
from access_policy import Access,registered
from audit import command,PROBE
from common import BASE,config,dump,inside,read_json,rundir,sandbox_env
from eval_pipelines.dfsfm_bridge import backend_status
from eval_pipelines.hloc_bridge import registrations,verify_consumer

def main(out):
    access=Access()
    env=sandbox_env(BASE/"work"/out.name/"dependency_check")
    info=read_json(out/"environment.json"); result={}
    for exe in info["dependencies"]:
        scans=command([exe,"-B","-c",PROBE,"selective_scan_cuda"],env,env["TMPDIR"])
        mamba=command([exe,"-B","-c","from importlib.metadata import version;print(version('mamba-ssm'))"],env,env["TMPDIR"])
        orig=info["dependencies"][exe]["mamba_ssm"]
        rec=dict(selective_scan_cuda=scans,mamba_distribution=mamba,mamba_import=orig["status"])
        if "0 active drivers" in orig.get("stderr",""):
            rec["mamba_import"]="NOT_VERIFIED"; rec["blocker"]="PENDING_SERVER_GPU"
        result[exe]=rec
    dump(out/"dependency_checks.json",result)
    import numpy as np
    arr=dict(mkpts0=np.zeros((0,2)),mkpts1=np.zeros((0,2)),native_idx=np.array([],np.int32))
    hloc=verify_consumer(inside(BASE/"work"/out.name/"hloc_contract"),"synthetic",[("a","b",arr)])
    third=dict(hloc=hloc,df_sfm=backend_status(access),registrations=registrations(),colmap=shutil.which("colmap"),official_backend_calls=0,
               remaining="核实上游版本和入口、合成 I/O、Aachen 配对清单、DF 两轮精修接口。")
    dump(out/"third_party.json",third)
    inventory=inside(out/"inventory.md")
    if inventory.exists():
        note="## 依赖复核"
        current=inventory.read_text()
        if note not in current:
            from common import atomic
            details=[f"- {exe}，Mamba {v['mamba_distribution']['stdout']}，导入 {v['mamba_import']}，先载入 Torch 后 selective_scan_cuda 返回码 {v['selective_scan_cuda']['rc']}。" for exe,v in result.items()]
            atomic(inventory,current.rstrip()+"\n\n"+note+"\n\n"+"\n".join(details)+"\n\n[受控子进程回执](dependency_checks.json)\n")
    print({k:(v["mamba_distribution"]["stdout"],v["mamba_import"],v["selective_scan_cuda"]["rc"]) for k,v in result.items()},third)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run-id",required=True)
    main(rundir(p.parse_args().run_id))
