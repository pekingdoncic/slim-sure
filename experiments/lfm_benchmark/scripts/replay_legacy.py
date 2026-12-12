import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server_guard import require_server
require_server()
import argparse
from access_policy import Access
from common import locked, log, rundir
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run-id",required=True)
    args=p.parse_args()
    out=rundir(args.run_id)
    import os
    os.environ["LFM_PAIR_ACCESS_JOURNAL"]=str(out/"access.jsonl")
    from eval_pipelines.legacy_replay import replay
    with locked(out/"session.lock"):
        result=replay(out,Access())
        log(out,"legacy_replay",**result)
        print(result)
        sys.exit(0 if result["status"]=="VERIFIED" else 2)
