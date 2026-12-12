"""Run one fair GPU slice of a registered published front end on a frozen manifest."""
import argparse
import os
from server_guard import require_server
require_server()
from common import BASE, locked, read_json, rundir, safe_name, sandbox_env, sha
from eval_pipelines.fixed8_multiview import datafile
from eval_pipelines.fixed8_gpu_turn import gpu_turn

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",type=safe_name,required=True)
    p.add_argument("--domain",choices=("tp","eth","inloc"),required=True)
    p.add_argument("--checkpoint-after-pairs",type=int,default=1200)
    args=p.parse_args()
    if args.checkpoint_after_pairs<1:p.error("positive pair count required")
    out=rundir(args.run_id);req=read_json(out/"request.json")
    if req["run"]!=args.run_id or args.domain not in req["datasets"] or not req["formal_test_requested_by_user"]:
        raise ValueError("run identity differs")
    src=out/(args.domain+"_inputs.json"); schedule=read_json(out/(args.domain+"_schedule.json"))
    if sha(src)!=schedule["file_sha256"] or sha(BASE/"eval_pipelines/fixed8_multiview.py")!=schedule["code_sha256"]:
        raise ValueError("frozen input schedule changed")
    arch=read_json(src)
    env=sandbox_env(BASE/"work"/args.run_id/"runtime")
    env["CUDA_VISIBLE_DEVICES"]=req["shared_gpu_exception"]["device"]
    os.environ.update(env)
    with locked(out/(args.domain+"_run.lock")),gpu_turn(out,req):
        if req["method"]=="slim_default_amp":
            from adapters.published_slim_amp import load_published
        else:
            from adapters.published import load_published
        from fixed8_benchmark import run
        run(out,args.domain,req,arch,resolver=datafile,checkpoint_after_pairs=args.checkpoint_after_pairs,loader=load_published)

if __name__=="__main__":main()
