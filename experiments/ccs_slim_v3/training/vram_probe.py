"""Admission subtracts only incremental process / allocator growth."""
import os
import subprocess
import time
from pathlib import Path

import torch
from experiments.ccs_slim_v2.training.vram_probe import Guard as V2Guard, GIB
from experiments.lowtex_pro5000_hr_aug.training.runtime import MemoryPressure
from experiments.lowtex_pro5000_hr_aug.utils.run_io import read


def free_gib():
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES","0")
    result = subprocess.check_output(["nvidia-smi","-i",gpu,"--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
    return float(result.strip())/1024


def admission(free, current, expected, cap, process=None):
    extra = max(0., expected-current)
    overhead = max(0.,process-current) if process is not None else 1.
    return free-extra >= 10 and expected <= 40 and max(expected,current)+overhead <= cap


def historical_peak(args,side,micro):
    folder = args.repo_root/"experiments/ccs_slim_v2/outputs/medium"/args.v2_report.name/"p4_v2"/f"R{side}"/"probe"
    for rows in sorted(folder.glob("trials_bfloat16.json")):
        for r in read(rows):
            if r["micro"]==micro and r["status"]=="PASS":
                return float(r["memory"]["reserved_gib"])
    return None


def estimate(args,side,micro,previous=None):
    reference = historical_peak(args,side,micro)
    if previous is not None:
        return min(reference*1.04, previous*2.05) if reference else previous*2.05
    return (reference or (4.0 if side==1024 else 5.7)*micro)*1.04


class Guard(V2Guard):
    def admit(self, expected):
        self.poll()
        x=self.last
        if not admission(x["free_gib"],x["current_reserved_gib"],expected,self.cap,x["process_gib"]):
            raise MemoryPressure(f"incremental reservation denied, expected={expected:.3f}, current={x}")
        self.check()


def require_possible(expected, cap):
    # A new process reserves approximately 1 GiB outside the allocator.
    if not admission(float("inf"), 0., expected, cap, 1.):
        raise ValueError(f"GPU request cannot fit: allocator estimate {expected:.3f} GiB, "
                         f"allocator limit 40 GiB, process overhead 1 GiB, process cap {cap:g} GiB")


def wait_for_capacity(expected,cap):
    require_possible(expected, cap)
    while not admission(free_gib() - 1., 0., expected, cap, 1.):
        print(f"Waiting for shared GPU headroom, expected allocator {expected:.2f} GiB",flush=True)
        time.sleep(30)
