"""Argument handling deliberately does not import torch or load any datasets."""
import argparse
import os
from pathlib import Path


def arguments(argv=None):
    p=argparse.ArgumentParser(description="CCS-SLiM R1216 development inference, latency and pose diagnostics")
    def add(name,env=None,**kw):
        val=os.environ.get(env or "DIAG_"+name.upper().replace("-","_"))
        if val is not None:kw["default"]=val
        p.add_argument("--"+name,**kw)
    add("mode",choices=("smoke","full"),default="smoke");add("gpu",default="0")
    for k in ("repo-root","v2-run-dir","v1-run-dir","data-root","texturepoor-root","python"):
        add(k)
    for name in ("jamma","sure","loma"):
        for field in ("dir","weights","python","adapter"):
            add(name+"-"+field,env=(name+"_"+field).upper())
    p.add_argument("--skip-external",action="store_true")
    p.add_argument("--resume",action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args=arguments(argv)
    os.environ["CUDA_VISIBLE_DEVICES"]=args.gpu
    from .runner import execute
    return execute(args)


if __name__=="__main__":
    raise SystemExit(main())
