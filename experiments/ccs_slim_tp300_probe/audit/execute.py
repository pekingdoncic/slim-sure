"""Server-only sequence and final workspace status audit."""
import os
from pathlib import Path
import subprocess
import sys
p=Path(__file__).resolve().parents[1]
root=p.parents[1]
sys.path.insert(0,str(p))
tmp=p/"runtime/tmp"
tmp.mkdir(parents=True,exist_ok=True)
os.environ.update(TMPDIR=str(tmp),PYTHONDONTWRITEBYTECODE="1",CUDA_VISIBLE_DEVICES="",GIT_OPTIONAL_LOCKS="0",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MPLCONFIGDIR=str(p/"runtime/mpl"))
from tpbase import *
from tpmodel import external_specs
from tprun import parser
runcheck()
def runlog(args,log):
    path=p/"audit"/log
    print("RUN",log,flush=True)
    with path.open("a") as f:
        subprocess.run(args,cwd=root,env=os.environ,stdout=f,stderr=subprocess.STDOUT,check=True)
try:
    for mode in ("smoke","full"):
        args=parser().parse_args(["--mode",mode,"--run-id","tp300_"+mode+"_01"])
        target=p/"reports"/mode/args.run_id;target.mkdir(parents=True,exist_ok=True)
        freeze(target,mode,external_specs(args))
    rel=str(p.relative_to(root));entry=rel+"/scripts/run_tp300_probe.sh"
    runlog([sys.executable,"-m","compileall","-q",rel],"compileall.log")
    runlog(["bash","-n",entry],"bash_n.log")
    runlog([sys.executable,"-m","pytest","-q","-o","cache_dir="+rel+"/.pytest_cache","--basetemp="+str(tmp/"pytest"),rel+"/tests/"],"pytest.log")
    for mode in ("smoke","full"):
        run_id="tp300_"+mode+"_01";folder=p/"reports"/mode/run_id
        a=["bash",entry,"--mode",mode,"--run-id",run_id,"--gpu","0","--workers","2"]
        if (folder/"run_status.json").exists():
            if read(folder/"run_status.json")["phase"]=="COMPLETE":continue
            a+=["--resume"]
        runlog(a,mode+".log")
finally:
    after=subprocess.check_output(["git","status","--short","--untracked-files=all"],cwd=root)
    (p/"audit/git_after.txt").write_bytes(after)
    before=(p/"audit/git_before.txt").read_text().splitlines()
    outside=lambda lines:sorted(x for x in lines if str(p.relative_to(root))+"/" not in x)
    af=outside(after.decode().splitlines());be=outside(before)
    dump(p/"audit/git_comparison.json",dict(before=len(before),after=len(after.splitlines()),outside_identical=(af==be),outside_added=sorted(set(af)-set(be))[:80],outside_removed=sorted(set(be)-set(af))[:80]))
