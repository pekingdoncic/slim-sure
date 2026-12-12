"""CPU-only, manifest-registered Short development replay. Run through scripts/run_prosac_probe.sh."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import json
import os
from pathlib import Path
import platform
import re
import signal
import socket
import sys
import time

from archive import BASE, DEFAULT_CACHE, MODELS, REPO, SCORE, SHORT_ID, check, compact, digest, load_pair, make_plan, model_record, read, registry, sha, write
from science import ANGLE_TOL, AUC_TOL, NOISE_SEEDS, RANDOM_IDS, SEED, cv, measurement, methods, np, ordered_sha, packed, sampson


def arguments():
    p=argparse.ArgumentParser(description=__doc__,epilog="Use --python PATH in the shell launcher to override PROSAC_PYTHON.")
    p.add_argument("--mode",choices=("quick","full"),required=True)
    p.add_argument("--models",default="P4_K8",help="Comma-separated P4_K8,P4_v2,fixed8 (trained Short)")
    p.add_argument("--workers",type=int,choices=[1],default=1,help="One low-priority serial CPU worker")
    p.add_argument("--time-budget-sec",type=float,help="Probe solving wall budget; quick 300 s / full unlimited by default")
    p.add_argument("--run-id",default=None)
    p.add_argument("--cache-root",type=Path,default=os.getenv("PROSAC_CACHE_ROOT",DEFAULT_CACHE),help="Archived v3_short_01 root (read only)")
    p.add_argument("--report-root",type=Path,default=os.getenv("PROSAC_REPORT_ROOT",BASE/"reports"),help="Output root within the probe directory")
    return p.parse_args()


def run_path(root,mode,run_id):
    root=Path(root).resolve()
    check(root.is_relative_to(BASE) and mode in ("quick","full") and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,95}",run_id),"report path/run ID")
    path=root/mode/run_id
    check(path.resolve().is_relative_to(BASE),"report symlink")
    return path


def dump_block(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(compact(obj).encode(),compresslevel=3,mtime=0))
    tmp.replace(path)


def get_block(path):
    return json.loads(gzip.decompress(path.read_bytes()))


class BudgetExpired(Exception):
    pass


def limited(fn,deadline):
    if deadline==float("inf"):return fn()
    left=deadline-time.monotonic()
    if left<=0:raise BudgetExpired
    def expired(signum,frame):raise BudgetExpired
    old=signal.signal(signal.SIGALRM,expired)
    try:
        signal.setitimer(signal.ITIMER_REAL,left)
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,old)


def run_probe(a):
    from reporting import finish
    guard=os.environ.get("PROSAC_WRITE_GUARD")
    check(guard and os.environ["CUDA_VISIBLE_DEVICES"]=="" and cv.getNumThreads()==1 and not cv.ocl.useOpenCL(),"CPU/write isolation")
    names=a.models.split(",")
    check(len(names)==len(set(names)) and set(names)<=set(MODELS),"unknown or duplicate models")
    cache=a.cache_root.resolve()
    base,cohorts=registry(cache)
    rid=a.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest=run_path(a.report_root,a.mode,rid)
    dest.mkdir(parents=True,exist_ok=False)
    specs=methods(a.mode)
    plan=make_plan(cohorts,a.mode)
    jobs=[dict(x,model=m) for x in plan for m in names]
    budget=a.time_budget_sec if a.time_budget_sec is not None else (300 if a.mode=="quick" else None)
    check(budget is None or (np.isfinite(budget) and budget>=0),"invalid time budget")
    registration=dict(plan=jobs,methods=[asdict(x) for x in specs],selection="inclusive evenly spaced rounded manifest positions; TP 10 and MD 2 per scene in quick; scene round-robin",seed=SEED,random_ids=RANDOM_IDS,noise_seeds=NOISE_SEEDS)
    write(dest/"plan.json",registration)
    models={m:model_record(cache,m) for m in names}
    reg=read(cache/"1029_frozen_ids.json")
    check(len(set(reg["all"]))==100 and len(set(reg["old_both_fail"]))==93 and set(reg["old_both_fail"])<=set(reg["all"]),"fixed 1029 IDs")
    native_src="experiments/ccs_slim_v2_diag/diag/native.py"
    code={str(f.relative_to(BASE)):sha(f) for f in [BASE/"science.py",BASE/"archive.py",BASE/"probe.py"]}
    source_hash={k:sha(REPO/k) for k in ("utils/metrics.py",native_src,"experiments/lowtex_pro5000_hr_aug/evaluation/pose.py")}
    cpu=next((x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")),"unknown")
    proto=dict(mode=a.mode,run_id=rid,host=socket.gethostname(),cpu=cpu,python=platform.python_version(),numpy=np.__version__,
        opencv=cv.__version__,opencv_build=digest(cv.getBuildInformation()),workers=a.workers,nice=os.getpriority(os.PRIO_PROCESS,0),
        opencv_threads=cv.getNumThreads(),opencl=cv.ocl.useOpenCL(),write_isolation=guard,source_run="v3_short_01",source_identity=SHORT_ID,
        weights=models,manifest_sha=base["manifest"],code_sha=code,source_sha=source_hash,plan_sha=digest(registration),
        budget_s=budget,seed=66,confidence=.99999,maxIters=1000,threshold_original_px=.5,threshold_normalized="0.5 / mean(K0.fx,K1.fy,K0.fx,K1.fy) from native estimate_pose",
        solvers={"RANSAC":int(cv.RANSAC),"USAC_PROSAC":int(cv.USAC_PROSAC),"USAC_MAGSAC":int(cv.USAC_MAGSAC)},
        sampling="A classic; B/C/D OpenCV USAC_PROSAC preset (progressive ranked sampling); MAGSAC independent preset",
        rng="cv2.setRNGSeed(66) before every call. The actual method-enum overload has no per-USAC randomGeneratorState argument; its internal state is not claimed to equal 66. Ranking PCG64 is independent.",
        tie_rule="native archived row index ascending; no deduplication",score_source=SCORE,retain_rule="ceil(fraction × N), prefix",
        coordinates="Array p=(x0,y0), q=(x1,y1), original pixel coordinates in 0to1 order after masked unpadding and native inverse resize. Valid rectangle [0,w) × [0,h) at both ends; no additional filtering.",
        mask_alignment="estimate and best recoverPose masks in solver order. Native index at position j = indices[j]; null means unavailable",
        sampson="F=K1^-T [t]x R K0^-1; squared Sampson in original px²; pass numerator <= denominator (1 px²), denominator > float64.tiny and norm(F)>=1e-15",
        coverage_rule="Occupied 32px cells of in-frame eligible points / (ceil(w/32)*ceil(h/32)); pooled endpoint numerators and denominators across specified pairs",
        auc_rule="scene-wise native recall-curve trapezoid at 5/10/20° on 0–100, then equal observed scenes; failures enter as +infinity; empty scenes NA",
        replay_atol_deg=ANGLE_TOL,replay_rtol=0,auc_atol=AUC_TOL,truth="GT and noisy GT are diagnostic only",
        random_rule="first 128 bits SHA256 canonical JSON [prosac-probe-v1,66,dataset,scene,pair_id,direction,ordering,number] into PCG64",
        noisy_rule="add sigma * fixed-seed standard normal to original finite squared Sampson error, calibrate sigma by per-pair rank correlation; undefined entries last, no member removed",
        fixed_93=reg["old_both_fail"],feature_status="RRU_FEATURES_NOT_CACHED",epe_status="No aligned per-final-match archived EPE/visibility arrays in these NPZs. No EPE arm.",
        methods=registration["methods"],random_ids=RANDOM_IDS,noise_seeds=NOISE_SEEDS,plan=jobs,
        implementation_tests=read(BASE/"audit/timings.json") if (BASE/"audit/timings.json").is_file() else {})
    write(dest/"protocol.json",proto)
    signature=digest([code,source_hash,proto["opencv_build"],proto["numpy"],cpu,proto["host"],base["forward"],base["solver_protocol"],SEED])
    storage=BASE/".runtime"/"results"/a.mode/signature
    items=[]; ledger=[]; partial=None; stop=None
    start=time.monotonic();deadline=start+budget if budget is not None else float("inf")
    for idx,item in enumerate(jobs):
        if time.monotonic()>=deadline:
            stop="solver time limit";break
        model=item["model"]
        data,raw=load_pair(cache,model,item,cohorts[item["dataset"]][item["manifest_ordinal"]])
        err,valid,eligible=sampson(data["meta"],raw["p"],raw["q"])
        check(int(eligible.sum())==data["archive_epi"],"archive epipolar count "+item["pair_id"])
        raw.update(sampson_px2=err,sampson_valid=valid,epi_pass=eligible)
        data["input_sha"]=ordered_sha(raw["p"],raw["q"],raw["score"],raw["native_index"])
        per=[]
        for spec in specs:
            key=digest([signature,MODELS[model][3],data["archive_receipt"],data["archive_blob"],asdict(spec)])
            saved=storage/key[:2]/(key+".gz")
            hit=saved.is_file()
            def calc():
                if hit:
                    envelope=get_block(saved)
                    check(envelope["key"]==key and digest(envelope["method"])==envelope["sha"],"method cache identity or content")
                    return envelope["method"]
                return measurement(spec,data,raw)
            try:
                entry=limited(calc,deadline)
            except BudgetExpired:
                partial=dict(item,interrupted_method=spec.name,finished=[x["row"]["method"] for x in per]);stop="solver time limit";break
            if not hit:dump_block(saved,dict(key=key,sha=digest(entry),method=entry))
            entry["row"]["cache_hit"]=hit
            per.append(entry)
            if spec.name=="A" and not entry["row"]["replay_ok"]:
                partial=dict(item,interrupted_method="native replay divergence",finished=["A"])
                stop="native replay divergence: inspect first A row, transform, image coordinates, normalized threshold and masks";break
        if per:
            pid=f"p{idx:05d}"
            block=dict(data=data,raw={k:packed(v) for k,v in raw.items()},methods=per)
            f=dest/"payloads"/(pid+".gz")
            dump_block(f,block)
            items.append(dict(item,block=pid,uid=data["uid"],raw_n=len(raw["p"])))
            ledger.extend(x["row"] for x in per)
        if stop:break
    proto.update(solve_wall_s=time.monotonic()-start,stop=stop or "all planned methods completed",partial=partial,
                 actual_pairs=len(items),method_rows=len(ledger),raw_matches=sum(x["raw_n"] for x in items))
    write(dest/"protocol.json",proto)
    finish(dest,proto,items,ledger,cache,cohorts)
    print("REPORT",dest,flush=True)


if __name__=="__main__":
    run_probe(arguments())
