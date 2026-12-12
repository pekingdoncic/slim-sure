"""Command-line entry point and transactional publication of the server audit."""
import argparse
import fcntl
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
PROJECT = BASE.parents[1]
REPORTS = BASE/"reports"


def seed_list(arg):
    try:
        values=[int(x) for x in arg.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seeds must be comma-separated integers") from exc
    if not values or len(values)!=len(set(values)) or any(v<0 or v>2**31-1 for v in values):
        raise argparse.ArgumentTypeError("unique signed-32-bit nonnegative seeds required")
    return values


def parse(argv=None):
    parser=argparse.ArgumentParser(description="1029 失败、LHG 多种子与历史复现归因（开发集）")
    ex=PROJECT/"experiments"
    parser.add_argument("--diag-run-dir",type=Path,default=ex/"ccs_slim_v2_diag/reports/full/20261202T142647713575Z_523e631f")
    parser.add_argument("--v2-run-dir",type=Path,default=ex/"ccs_slim_v2/reports/medium/v2_medium_01")
    parser.add_argument("--v1-run-dir",type=Path,default=ex/"lowtex_pro5000_hr_aug/reports/medium/medium_adapt_20261128T144231Z")
    parser.add_argument("--seeds",type=seed_list,default=list(range(10)),metavar="0,1,...,9")
    parser.add_argument("--gpu",default="0")
    return parser.parse_args(argv)


def main():
    args=parse()
    os.environ["CUDA_VISIBLE_DEVICES"]=args.gpu
    from .isolate import restrict_writes
    abi=restrict_writes(BASE,devices=True,cuda_threads='launcher')
    from .common import Inputs,git_outside,read,write,sha
    from .solver import Solver
    from . import audit_1029,audit_lhg_multiseed,audit_repro_diff,publication
    REPORTS.mkdir(exist_ok=True)
    with (BASE/"cache/run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        initial=git_outside()
        state=REPORTS/"status.json"
        ts=lambda:datetime.now(timezone.utc).isoformat()
        def progress(stage):
            write(state,dict(status="RUNNING",stage=stage,updated=ts()))
            print(stage,flush=True)
        try:
            progress("验证开发集与逐对匹配")
            with tempfile.TemporaryDirectory(prefix="publish-",dir=BASE/"cache") as tmp:
                tmp=Path(tmp)
                inputs=Inputs(args)
                solver=Solver(args.seeds)
                progress("1/3 1029 六类失败与翻转")
                failures,flips=audit_1029.run(inputs,tmp)
                progress("2/3 固定匹配 LHG 多种子")
                lhg=audit_lhg_multiseed.run(inputs,solver,tmp)
                progress("3/3 历史差异、固定种子打乱输入与重复前向")
                repro=audit_repro_diff.run(inputs,solver,args,tmp)
                if git_outside()!=initial:
                    raise RuntimeError("Git status outside the audit changed during execution")
                protocol=publication.protocol_info(inputs,solver)
                publication.report(tmp,inputs,args,failures,flips,lhg,repro,protocol)
                write(tmp/"audit_summary.json",dict(failures=failures,flips=flips,lhg=lhg,repro=repro,
                      protocol=protocol,landlock_abi=abi,protected_git_equal=True,diag_run=inputs.diag.name,seeds=args.seeds))
                from .verify import check
                check(tmp)
                files=sorted(tmp.iterdir(),key=lambda f:f.name=="REPRO_AUDIT_REPORT.md")
                sums={f.name:sha(f) for f in files}
                for f in files:os.replace(f,REPORTS/f.name)
                write(state,dict(status="COMPLETE",updated=ts(),diag_identity=inputs.ident["identity"],sha256=sums))
                print("COMPLETE",REPORTS/"REPRO_AUDIT_REPORT.md",flush=True)
        except BaseException as err:
            write(state,dict(status="FAILED",reason=repr(err),updated=ts()))
            raise


if __name__=="__main__":
    main()
