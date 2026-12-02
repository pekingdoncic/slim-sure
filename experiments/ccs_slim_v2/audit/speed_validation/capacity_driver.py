"""A standard-library waiter for a serial, exclusive-device capacity study."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time

import capacity_study as capacity
import driver
import study
from capacity_report import render

HERE=Path(__file__).resolve().parent


def set_state(name,**fields):
    driver.state(name,output=capacity.OUT,**fields)


def wait_for_slot(prior=None):
    previous=None
    while True:
        reason=study.gate()
        status="WAITING_FOR_FORMAL"
        if not reason and prior is not None:
            if capacity.take_shared_prior_lease(prior):
                return
            reason="Earlier speed validation holds its controller lease"
            status="WAITING_FOR_44_GIB_STUDY"
        elif not reason:
            reason=capacity.exclusive_blocker()
            if reason is None:
                return
            status="WAITING_FOR_EXCLUSIVE_GPU"
        live=study.read(study.FORMAL/"live_status.json") if (study.FORMAL/"live_status.json").is_file() else {}
        set_state(status,reason=reason,formal_step=live.get("step"),model=live.get("model"),
                  side=live.get("resolution"),gpu_workers=0)
        if reason!=previous:
            render()
            print(study.now(),reason,flush=True)
        previous=reason
        time.sleep(60)


def manifest():
    return dict(formal_run=study.RUN,models=list(study.MODELS),resolution=1216,device="GPU 0 exclusive",
                process_cap_and_allocator_target_gib=capacity.ALLOCATOR_LIMITS,minimum_free_gib=capacity.HEADROOM,
                effective_batch=16,precision="bfloat16",warmup_updates=study.WARMUP,measured_updates=study.MEASURE,
                repetitions=2,order="adjacent 44/60 pairs, reversed second repetition",
                cases=[dict(model=m,side=s,case=c,repeat=r) for m,s,c,r in capacity.plan()])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--plan",action="store_true")
    if parser.parse_args().plan:
        print(json.dumps(manifest(),indent=2))
        return
    capacity.OUT.mkdir(exist_ok=True,parents=True)
    with (capacity.OUT/"controller.lock").open("a") as lease:
        try:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("Capacity controller already running.")
            return
        signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
        study.write(capacity.OUT/"plan.json",manifest())
        queue=driver.ArmQueue(capacity.OUT,HERE/"capacity_worker.py",capacity.arm_dir,
                              wait_for_slot,capacity.exclusive_blocker,render)
        try:
            with (study.OUT/"controller.lock").open("rb") as prior:
                wait_for_slot(prior)
                for case in capacity.plan():
                    driver.run_arm(*case,lease_fd=lease.fileno(),queue=queue,extra_fds=(prior.fileno(),))
            result=render()
            statuses=[r["status"] for m in result["models"].values() for cell in m["profiles"].values()
                      for arm in cell["arms"].values() for r in arm]
            complete=all(s in ("PASS","RESOURCE_PRESSURE") for s in statuses) and all(
                m["best_per_budget"]["status"]=="MEASURED" for m in result["models"].values())
            set_state("COMPLETE" if complete else "COMPLETE_WITH_GAPS",passed=statuses.count("PASS"),
                      pressure=statuses.count("RESOURCE_PRESSURE"),total=len(statuses),gpu_workers=0)
            render()
        except Exception as exc:
            set_state("CONTROLLER_ERROR",error=str(exc),gpu_workers=0)
            render()
            raise


if __name__=="__main__":
    main()
