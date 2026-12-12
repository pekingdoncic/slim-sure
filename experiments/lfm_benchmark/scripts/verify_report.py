"""Repeat report in a new CPU process with Python file access to every dataset and historical/cache tree denied."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server_guard import require_server
ROOT=require_server()
import argparse
import os
import runpy
from access_policy import Access
from common import BASE,dump,inside,read_json,rundir,sha
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run-id",required=True);args=p.parse_args()
    out=rundir(args.run_id)
    watched=("BENCHMARK_REPORT.md","pairs.csv","solver_trials.csv","metrics.json","comparison.csv","module_status.json")
    before={name:sha(inside(out/name)) for name in watched}
    rejected=[]
    def audit_open(event,data):
        if event!="open" or not isinstance(data[0],(str,bytes,os.PathLike)): return
        path=Path(os.fsdecode(data[0])).absolute()
        if (path.is_relative_to(ROOT/"data") or path.is_relative_to(BASE/"cache_matches") or
            (path.is_relative_to(ROOT/"experiments") and not path.is_relative_to(BASE)) or
            path.suffix in (".npz",".h5",".ckpt",".png",".jpg")):
            rejected.append(str(path)); raise PermissionError("ledger-only rebuild refused source "+str(path))
    sys.addaudithook(audit_open)
    sys.argv=[str(BASE/"benchmark.py"),"report","--run-id",args.run_id]
    try: runpy.run_path(sys.argv[0],run_name="__main__")
    except SystemExit as e: rc=e.code
    after={name:sha(inside(out/name)) for name in watched}
    result=dict(rc=rc,identical=before==after,sha256=after,rejected_access_attempts=rejected,model_receipt=read_json(out/"report_receipt.json"))
    dump(out/"report_rebuild.json",result)
    if rc or before!=after or rejected: raise SystemExit(1)
    print("ledger-only rebuild identical",len(watched),"files")
