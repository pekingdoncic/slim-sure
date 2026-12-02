"""One guarded, real training replay for the separate 44/60 GiB capacity comparison."""
import argparse
import fcntl
from hashlib import sha256
from pathlib import Path
import sys
import traceback

import capacity_study as capstudy
import study


def run_case(args, directory):
    from experiments.lowtex_pro5000_hr_aug.training.runtime import is_memory_failure
    from capacity_guard import CapacityGuard, OtherComputeProcess
    from measure import run

    cap, micro, mode = capstudy.CASES[args.case]
    descriptor = dict(model=args.model, side=args.side, case=args.case, repeat=args.repeat,
                      variant=mode, micro=micro, process_cap_gib=cap, allocator_limit_gib=capstudy.ALLOCATOR_LIMITS[cap],
                      required_free_gib=capstudy.HEADROOM, effective=16, accumulation=16//micro)
    study.write(directory/"case.json", descriptor)
    guard = None
    result = {}
    try:
        guard = CapacityGuard(cap, directory/"memory.json")
        spec = argparse.Namespace(model=args.model, side=args.side, variant=mode, repeat=args.repeat)
        result = run(spec, directory, guard, micro=micro, cache_dir=capstudy.OUT/"data_index")
        memory = result["memory"]
        if not memory["exclusive_samples"] or memory["foreign_compute_seen"]:
            raise OtherComputeProcess("exclusive-device telemetry is incomplete")
    except Exception as exc:
        if isinstance(exc, OtherComputeProcess) or getattr(guard, "foreign_pids", None):
            status = "YIELDED"
        elif getattr(guard, "violation", None):
            status = "LIMIT_EXCEEDED"
        elif is_memory_failure(exc):
            status = "RESOURCE_PRESSURE"
        else:
            status = "ERROR"
        path = directory/"memory.json"
        result = dict(status=status, error=str(exc), trace=traceback.format_exc(),
                      memory=study.read(path) if path.is_file() else {})
    finally:
        if guard is not None:
            guard.close()
    if guard is not None and guard.foreign_pids:
        result.update(status="YIELDED",error=f"other GPU processes {sorted(guard.foreign_pids)}")
    elif guard is not None and guard.violation:
        result.update(status="LIMIT_EXCEEDED",error=guard.violation)
    elif guard is not None and guard.error and result.get("status")=="PASS":
        result.update(status="RESOURCE_PRESSURE",error=guard.error)
    fingerprint = sha256()
    for name in ("capacity_study.py","capacity_guard.py","capacity_worker.py"):
        fingerprint.update(name.encode())
        fingerprint.update((Path(__file__).parent/name).read_bytes())
    result.update(descriptor,capacity_code=fingerprint.hexdigest(),completed=study.now())
    study.write(directory/"result.json",result)
    print(result["status"],result.get("error",""),flush=True)
    return {"PASS":0,"YIELDED":76,"RESOURCE_PRESSURE":75,"LIMIT_EXCEEDED":1,"ERROR":1}[result["status"]]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=study.MODELS);p.add_argument("side",type=int,choices=(1216,))
    p.add_argument("case",choices=capstudy.CASES);p.add_argument("repeat",type=int,choices=(1,2))
    p.add_argument("attempt",type=int)
    a=p.parse_args()
    if a.attempt<1:
        p.error("attempt must be positive")
    blocked=study.gate()
    if blocked:
        print("Formal training holds priority:",blocked,flush=True)
        return 76
    with (study.OUT/"controller.lock").open("rb") as prior:
        if not capstudy.take_shared_prior_lease(prior):
            print("Earlier diagnostic queue owns the GPU slot.",flush=True)
            return 76
        blocked=capstudy.exclusive_blocker()
        if blocked:
            print(blocked,flush=True)
            return 76
        capstudy.OUT.mkdir(parents=True,exist_ok=True)
        with (capstudy.OUT/"worker.lock").open("a") as singleton:
            try:
                fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                return 76
            directory=capstudy.arm_dir(a.model,a.side,a.case,a.repeat)/f"attempt_{a.attempt:02d}"
            directory.mkdir(parents=True,exist_ok=False)
            return run_case(a,directory)


if __name__=="__main__":
    sys.exit(main())
