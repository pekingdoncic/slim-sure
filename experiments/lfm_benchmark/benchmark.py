#!/usr/bin/env python3
import sys
sys.dont_write_bytecode=True
from server_guard import require_server
ROOT=require_server()
import argparse
import os
import time
from access_policy import Access, PLAN, require_plan
from common import BASE, dump, inside, locked, log, read_json, rundir, safe_name, sandbox_env

def parser():
    p=argparse.ArgumentParser(description="服务器局部特征匹配离线评测，限定 Stage 0 / 1A。")
    subs=p.add_subparsers(dest="action",required=True)
    for name in ("audit","plan","run","evaluate","report"):
        q=subs.add_parser(name)
        q.add_argument("--run-id",required=True,type=safe_name)
        for k in ("data","repos","weights"): q.add_argument("--"+k+"-root")
        if name=="plan":
            q.add_argument("--priority",choices=["p0"],required=True)
            q.add_argument("--dry-run",action="store_true",required=True)
        if name in ("run","evaluate"):
            q.add_argument("--plan",required=True,help="tp_dev_smoke9；tp_dev、anchors_dev、正式 P0/Ours 已封存")
            q.add_argument("--models",required=True)
            q.add_argument("--cache-only",action="store_true")
        if name=="run":
            q.add_argument("--gpus",required=True,help="已盘点的物理卡编号，以逗号分隔；无空闲设备填 none")
            q.add_argument("--resume",action="store_true")
            q.add_argument("--verify-resume",action="store_true")
            q.add_argument("--fail-after-first-shard",action="store_true")
            q.add_argument("--shard-size",type=int,default=2)
        if name=="evaluate":
            q.add_argument("--protocol",choices=["r0","r5","u0","u5","u_score","m10k_space"],required=True)
            q.add_argument("--infer-hash",help="显式缓存身份；缺省采用此 run 与模型绑定的唯一身份")
    return p

def execute(args):
    if args.action in ("run","evaluate"):
        require_plan(args.plan)
        if args.models!="s832": raise PermissionError("本轮真实方法仅 s832；其他方法仅登记")
    a=Access({k:getattr(args,k+"_root") for k in ("data","weights","repos")})
    out=rundir(args.run_id)
    out.mkdir(parents=True,exist_ok=True)
    os.environ["LFM_PAIR_ACCESS_JOURNAL"]=str(inside(out/"access.jsonl"))
    env=sandbox_env(BASE/"work"/out.name/"controller")
    for k,v in env.items():
        if k!="CUDA_VISIBLE_DEVICES": os.environ[k]=v
    started=time.monotonic()
    with locked(out/"session.lock"):
        progress=read_json(out/"progress.json") if (out/"progress.json").exists() else {"stages":[],"policy":"STAGE_0_1A_ONLY","sealed":{"md":"NOT_RUN","sn":"NOT_RUN","tp14":"NOT_RUN"}}
        rc=0
        try:
            if args.action=="audit":
                from audit import audit
                result=audit(out,a)
            elif args.action=="plan":
                from planning import plan
                result=plan(out)
            elif args.action=="run":
                from adapters.registry import run
                rc,result=run(out,a,args)
            elif args.action=="evaluate":
                if not args.cache_only: raise PermissionError("evaluate requires --cache-only")
                from eval_pipelines.evaluate import evaluate
                rc,result=evaluate(out,a,args)
            else:
                from reporting.report import report
                result=report(out,a)
        except Exception as exc:
            log(out,"error",stage=args.action,reason=repr(exc))
            rc=1
            result={"status":"ERROR","reason":repr(exc)}
            import traceback
            traceback.print_exc()
        elapsed=time.monotonic()-started
        progress["stages"].append(dict(stage=args.action,rc=rc,seconds=elapsed,result=result))
        dump(out/"progress.json",progress)
        log(out,"stage",stage=args.action,rc=rc,elapsed_s=elapsed)
        print(args.action,rc,result,flush=True)
        return rc

if __name__=="__main__":
    sys.exit(execute(parser().parse_args()))
