import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server_guard import require_server
ROOT=require_server()
import argparse
import hashlib
import os
import numpy as np
from access_policy import Access,HISTORY,OFFICIAL_SHA,registered
from adapters.import_legacy_cache import MODELS
from common import BASE,digest,dump,inside,read_json,rundir,sha,table

def fingerprint(a):
    a=np.ascontiguousarray(a)
    return hashlib.sha256(str((a.dtype,a.shape)).encode()+a.tobytes()).hexdigest()

def verify_sources(out):
    a=Access(); os.environ["LFM_PAIR_ACCESS_JOURNAL"]=str(inside(out/"access.jsonl"))
    hist=read_json(registered(ROOT,HISTORY+"/identity.json"))
    weight_paths={"S832":"ckpt/megadepth_19epochs.ckpt","P4":"experiments/ccs_slim_v2/outputs/medium/v2_medium_01/p4_v2/R1216/checkpoint_best.ckpt",
                  "F8":"experiments/ccs_slim_v3/reports/medium/v3_medium_fixed8_01/groups/fixed8/R1216/checkpoint_0.ckpt"}
    assets={}
    for key,rel in weight_paths.items():
        p=registered(ROOT,rel); h=sha(p)
        if str(p)!=hist["weights"][key]["path"] or h!=hist["weights"][key]["sha256"]: raise ValueError("checkpoint lineage "+key)
        assets[key]=dict(path=rel,sha256=h)
    branches={"medium_P16":("medium/v3_medium_fixed8_01/frozen_routes/K16",MODELS["P16"]),
              "medium_P8":("medium/v3_medium_fixed8_01/frozen_routes/K8",MODELS["P8"]),
              "medium_fixed8":("medium/v3_medium_fixed8_01/groups/fixed8/R1216/dev",MODELS["F8"]),
              "prosac_P4_K8":("short/v3_short_01/frozen_routes/K8","592700e6b1e7120ac2c6400313f8eae66d4d0c493ddc2c0fbf6b0068716b01c1"),
              "prosac_P4_v2":("short/v3_short_01/eval_baselines_unified/P4_v2/development","67f93503dfdd1419c8d8ab7c2a1c6d3cf61d56d01838d14d2afedfd77cd89245"),
              "prosac_short_fixed8":("short/v3_short_01/groups/fixed8/R1216/dev","44a3a2abe8056081077d53580fbb154789625926ebfb7f9662ba6352b7178fcd")}
    records=[]
    for label,(sub,ident) in branches.items():
        for r in a.select(a.manifest["rows"]):
            a.record("targeted_v3_source_"+label,r)
            key=digest(["tp",r["scene"],r["legacy_id"],"0to1"])
            stem=f"experiments/ccs_slim_v3/reports/{sub}/pairs/{key}"
            receipt=registered(ROOT,stem+".json"); p=registered(ROOT,stem+".npz")
            if not receipt.is_file() or not p.is_file():
                records.append(dict(branch=label,id=r["id"],status="MISSING")); continue
            data=read_json(receipt); pay=data["payload"]; row=pay["row"]
            if data["identity"]!=ident or digest(pay)!=data["digest"] or sha(p)!=pay["files"][p.name]: raise ValueError("source receipt identity "+label)
            if row["frames"]!=["data/TexturePoorSfM_dataset/"+rel for rel in r["paths"]] or row["pair_id"]!=r["legacy_id"] or row["direction"]!="0to1":
                raise ValueError("pair direction/source")
            with np.load(p,allow_pickle=False) as blob:
                if any(fingerprint(blob[v])!=row["matches_hash"][v] for v in ("p","q","score")): raise ValueError("upstream arrays differ")
                n=len(blob["p"])
            if n!=row["n_matches"]: raise ValueError("source point count")
            exact=fingerprint(np.arange(n,dtype=np.int64))==row["matches_hash"].get("live")
            records.append(dict(branch=label,id=r["id"],status="VERIFIED_SOURCE",source=stem+".npz",sha256=pay["files"][p.name],points=n,
                                postfilter_order="archived NPZ rows",prefilter_indices="digest_equals_row_ordinals" if exact else "digest_only",source_identity=ident))
    table(out/"archive_sources.csv",records,["branch","id","status","source","sha256","points","prefilter_indices"])
    dump(out/"registered_assets.json",dict(weights=assets,p16_forward=hist["effective_forward"],p16_nominated=hist["P4_nominated"],
                    v2=dict(status="SKIPPED_SCOPE",reason="domain-wide JSONL; no targeted stored TP p/q/score arrays in v2 evaluation/dev.py"),
                    prosac_global_results=dict(status="SKIPPED_SCOPE",reason="joint MD/TP result ledger; only explicitly addressable TP source blobs checked"),
                    targeted_source_count=len(records),verified=sum(r["status"]=="VERIFIED_SOURCE" for r in records)))
    print("targeted",len(records),"verified",sum(r["status"]=="VERIFIED_SOURCE" for r in records),"weights",list(assets))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run-id",required=True)
    verify_sources(rundir(p.parse_args().run_id))
