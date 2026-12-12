import argparse
import os
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server_guard import require_server
require_server()
from access_policy import Access
from adapters.base import gpu_rows,inference_spec
from audit import gpu_inventory
from common import BASE,atomic,config,digest,dump,inside,read_json,rundir,table
def capture(out):
    a=Access()
    os.environ["LFM_PAIR_ACCESS_JOURNAL"]=str(inside(out/"access.jsonl"))
    devices=gpu_rows(gpu_inventory())
    candidate=inference_spec(a,out,devices)
    dump(out/"candidate_identity.json",dict(status="STATIC_PREFLIGHT",inference_spec=candidate,sha256=digest(candidate),model_loads=0,forward_calls=0,
                                            model_config="official outdoor + registered S832 threshold and preprocessing"))
    path=inside(BASE/"pairs/tp_dev_smoke9.csv")
    records=[dict(id=r["id"],legacy_id=r["legacy_id"],scene=r["scene"],ordinal=r["ordinal"],source_scene_ordinal=r["scene_ordinal"],
                  image0=r["paths"][0],image1=r["paths"][1],direction=r["direction"]) for r in a.manifest["rows"]]
    if not path.exists(): table(path,records,list(records[0]))
    else:
        import csv
        with path.open() as f: existing=list(csv.DictReader(f))
        if existing!=[{k:str(v) for k,v in row.items()} for row in records]: raise ValueError("existing directed list differs")
    print("S832 config/preprocessing/weight/inputs/environment",digest(candidate),"pairs",len(records),"no model import")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run-id",required=True)
    capture(rundir(p.parse_args().run_id))
