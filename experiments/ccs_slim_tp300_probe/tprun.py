import argparse
import concurrent.futures
import fcntl
import re
import traceback
from tpmodel import external_specs
from tpforward_cache import ensure_forward
from tpreport import *

def parser():
    p=argparse.ArgumentParser(description="TP300 zero-training verification (ai-px only)")
    p.add_argument("--stages",choices=("A","ABC"),default="ABC")
    p.add_argument("--mode",choices=("smoke","full"),required=True)
    p.add_argument("--run-id",required=True)
    p.add_argument("--resume",action="store_true");p.add_argument("--cache-only",action="store_true")
    p.add_argument("--gpu",type=int,default=0);p.add_argument("--workers",type=int,default=2)
    p.add_argument("--report-only",action="store_true")
    p.add_argument("--roma-dir");p.add_argument("--loma-dir")
    return p

def run(args):
    runcheck()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CUDA must be invisible to coordinator")
    check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",args.run_id) and args.workers>0 and args.gpu>=0,"run arguments")
    out=BASE/"reports"/args.mode/args.run_id
    out.mkdir(exist_ok=True,parents=True)
    with (out/"run.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=out/"run_status.json"
        check(not status.exists() or args.resume or args.report_only,"run exists; use --resume")
        rows=cohort(args.mode);ext=external_specs(args)
        phase="audit"
        def log(phase,**kw):
            msg=dict(phase=phase,time=time.strftime("%Y-%m-%dT%H:%M:%S%z"),**kw)
            dump(status,msg);print(json.dumps(msg,ensure_ascii=False),flush=True)
        try:
            if args.report_only:
                ph=read(out/"identity.json")["protocol_sha256"]
                ext=read(out/"external_status.json") if (out/"external_status.json").exists() else ext
            else:
                log(phase);ph=freeze(out,args.mode,ext)
            def compute(models,names,selected=None):
                if args.report_only:return
                tasks=[(out,m,r,tuple(names),ph,selected) for m in models for r in rows]
                with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
                    futures=[pool.submit(work,arg) for arg in tasks]
                    for i,f in enumerate(concurrent.futures.as_completed(futures),1):
                        f.result()
                        if i%100==0 or i==len(futures):log(phase,done=i,total=len(futures))
            phase="A_R0";log(phase);compute(MODELS,("R0",))
            # A second pass only begins once native comparisons were persisted for the whole cohort.
            if not args.report_only:
                native=[next(x for x in read(paths(out,m,r)[1])["records"] if x["method"]=="R0") for m in MODELS for r in rows]
                csvout(out/"R0_audit.csv",native)
            phase="A_matrix";log(phase);compute(MODELS,COMMON[1:])
            # On ABC resume the sources may already have extra solver arms. Report A from common rows only.
            phase="A_report";log(phase);selected,info=report(out,rows,list(MODELS),ext,"A")
            dump(out/"stage_A/status.json",dict(phase="COMPLETE",selected=selected,**info))
            print("A REPORT",selected,info,flush=True)
            if args.stages=="A":
                for f in (out/"stage_A").iterdir():
                    if f.name!="status.json" and f.is_file(): atomic(out/f.name,lambda g,f=f:g.write(f.read_bytes()),True)
                log("COMPLETE",stages="A",**info);return
            phase="B_S832";log(phase)
            if not args.report_only:
                ensure_forward(out,"S832",rows,args,ph)
            phase="B_matrix";log(phase);compute(["S832"],COMMON)
            available=[]
            for m,spec in ext.items():
                if spec["status"]=="SKIPPED":continue
                if not args.report_only and ensure_forward(out,m,rows,args,ph,spec) is False:
                    spec.update(status="SKIPPED",missing=[(out/(m+"_worker.log")).read_text()[-500:]])
                    continue
                compute([m],COMMON);available.append(m);spec.update(status="COMPLETE")
            dump(out/"external_status.json",ext)
            phase="C_fusion";log(phase,selected=selected);compute(["FUSE"],COMMON,selected)
            phase="C_space_MAGSAC";log(phase);compute([selected,"S832","FUSE",*available],EXTRA,selected)
            phase="C_report";log(phase)
            _,info=report(out,rows,[*MODELS,"S832",*available,"FUSE"],ext,"ABC",selected)
            log("COMPLETE",stages="ABC",selected=selected,external={k:x["status"] for k,x in ext.items()},**info)
            sys.path.insert(0,str(BASE/"audit"))
            from finalize import finalize
            finalize(out,rerender=False)
        except BaseException as exc:
            log("INCOMPLETE",failed_phase=phase,error=repr(exc));raise

if __name__=="__main__":
    run(parser().parse_args())
