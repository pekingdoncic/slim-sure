"""Post-run engineering acceptance for Smoke. No training-mode launch is permitted here."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime,timezone
from experiments.lowtex_pro5000_hr_aug.utils.run_io import read,write
from experiments.ccs_slim_v3.training.options import EXP


def main(r):
    r=r.resolve()
    if r.parent!=EXP/"reports/smoke" or read(r/"run.json")["phase"]!="COMPLETE":raise ValueError("completed Smoke run required")
    root=EXP.parents[1];report=EXP/"audit";now=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    logs=report/now;logs.mkdir()
    script="experiments/ccs_slim_v3/scripts/run_v3_pipeline.sh"
    prefix="experiments.ccs_slim_v3."
    commands=[("compile",[sys.executable,"-m","compileall","-q","experiments/ccs_slim_v3"]),
              ("syntax",["bash","-n",script]),("help",["bash",script,"--help"]),
              ("pytest",[sys.executable,"-m","pytest","-q","-o","cache_dir=experiments/ccs_slim_v3/.pytest_cache","experiments/ccs_slim_v3/tests/"]),
              ("native_training_trace",[sys.executable,"-m",prefix+"audit.trace_training",str(r)]),
              ("actual_transition_replay",[sys.executable,"-m",prefix+"audit.replay_transition",str(r)]),
              ("baseline_cache",[sys.executable,"-m",prefix+"audit.verify_baseline_cache",str(r)]),
              ("external_inventory",[sys.executable,"-m",prefix+"audit.eval_external_dev",str(r),"--inventory"]),
              ("summary_rebuild",[sys.executable,"-m",prefix+"training.summarize_results",str(r)]),
              ("git_status",["git","status","--short","--untracked-files=all"])]
    for key,cmd in commands:
        tic=time.monotonic()
        env=dict(os.environ,PYTEST_ADDOPTS="--basetemp="+str(EXP/".cache/tmp/pytest_final"))
        with (logs/(key+".log")).open("w") as f:
            code=subprocess.run(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
        write(logs/(key+".json"),dict(command=cmd,seconds=time.monotonic()-tic,exit=code,log=str(logs/(key+".log"))))
        print(key,code,round(time.monotonic()-tic,2),flush=True)
        if code:raise RuntimeError((logs/(key+".log")).read_text()[-2700:])
    status=subprocess.check_output(["git","status","--short","--untracked-files=all","--",".",":(exclude)experiments/ccs_slim_v3"],cwd=root)
    (report/"after.status").write_bytes(status)
    protected=["experiments/lowtex_e2e_v1","experiments/lowtex_pro5000_hr_aug","experiments/ccs_slim_v2","experiments/ccs_slim_v2_diag","src","configs","utils","ckpt"]
    binary=subprocess.check_output(["find",*protected,"-type","f","-printf","%p\\t%s\\t%T@\\n"],cwd=root)
    ordered=subprocess.run(["sort"],input=binary,capture_output=True,check=True,env=dict(os.environ,LC_ALL="C")).stdout
    import hashlib
    (report/"after.protected").write_text(hashlib.sha256(ordered).hexdigest()+"  -\n")
    from .verify_delivery import main as verify
    verify(r)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("run",type=Path);main(parser.parse_args().run)
