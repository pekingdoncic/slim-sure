#!/usr/bin/env python3
"""Registered first-stage inference for the fixed8 multi-view and localization tasks."""
import argparse
import os
import sys
sys.dont_write_bytecode=True
from server_guard import require_server
require_server()
from common import BASE,digest,dump,inside,locked,read_json,rundir,safe_name,sandbox_env,sha
from fixed8_benchmark import run
from eval_pipelines.fixed8_multiview import freeze,datafile,NAMES

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run-id",type=safe_name,required=True)
    p.add_argument("--domain",choices=sorted(NAMES),required=True);p.add_argument("--phase",choices=["prepare","run"],required=True)
    p.add_argument("--checkpoint-after-pairs",type=int,help="Yield after this many newly committed pairs at a shard boundary.")
    args=p.parse_args()
    if args.checkpoint_after_pairs is not None and args.checkpoint_after_pairs<1:p.error("checkpoint pair count must be positive")
    out=rundir(args.run_id);r=read_json(out/"request.json")
    if not r.get("formal_test_requested_by_user") or not r.get("user_confirmed_named_development_checkpoint") or args.domain not in r["datasets"] or r["run"]!=args.run_id:raise PermissionError("missing named formal authorization")
    env=sandbox_env(BASE/"work"/args.run_id/"runtime")
    if args.phase=="run":env["CUDA_VISIBLE_DEVICES"]=r["shared_gpu_exception"]["device"]
    os.environ.update(env)
    with locked(out/(args.domain+"_"+args.phase+".lock")):
        record=out/(args.domain+"_schedule.json");source=out/(args.domain+"_inputs.json")
        if args.phase=="prepare":
            arch=freeze(out,args.domain)
            dump(record,dict(file_sha256=sha(source),dataset=args.domain,rows=len(arch["rows"]),images=len(arch["images"]),details=arch["details"],code_sha256=sha(BASE/"eval_pipelines/fixed8_multiview.py")))
        else:
            receipt=read_json(record)
            if sha(source)!=receipt["file_sha256"] or sha(BASE/"eval_pipelines/fixed8_multiview.py")!=receipt["code_sha256"]:raise ValueError("frozen multi-view inventory changed")
            arch=read_json(source)
            from eval_pipelines.fixed8_gpu_turn import gpu_turn
            with gpu_turn(out,r):
                if args.domain == "eth":
                    run(out,args.domain,r,arch,resolver=datafile,checkpoint_after_pairs=args.checkpoint_after_pairs)
                else:
                    from adapters.fixed8_formal import ROOT
                    sys.path.insert(0,str(ROOT))
                    from eval_pipelines.fixed8_decode_cache import reuse_decodes
                    with reuse_decodes(args.domain,arch["images"],out/(args.domain+"_decode_cache.json")):
                        run(out,args.domain,r,arch,resolver=datafile,checkpoint_after_pairs=args.checkpoint_after_pairs)
if __name__=="__main__":main()
