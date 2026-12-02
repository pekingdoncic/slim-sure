"""Shared-device allocation envelope and isolated, throughput-ranked microbatch trials."""
import os
import subprocess
import sys
import threading
from pathlib import Path
from ..common import PKG, read, write
from experiments.lowtex_pro5000_hr_aug.training.runtime import MemoryPressure, smi

GIB = 1024 ** 3
CANDIDATES = (2, 4, 8, 16)


def envelope(cap, free, own, reserved):
    # The driver already subtracted this process. Allow only incremental growth.
    if not 0 < cap <= 44 or min(free, own, reserved) < 0:
        raise ValueError("invalid process cap or memory reading")
    overhead = max(0., own - reserved)
    process_limit = min(cap, own + free - 10.)
    return max(0., min(40., process_limit - overhead))


def fits(cap, free, own, reserved):
    return free >= 10 and own <= cap and reserved <= envelope(cap, free, own, reserved)


class Guard:
    def __init__(self, cap, path):
        import torch
        self.torch = torch
        self.cap = cap
        self.path = path
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("one visible CUDA device required")
        props = torch.cuda.get_device_properties(0)
        self.total = props.total_memory/GIB
        selected = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
        devices = smi("gpu", "index,uuid,name")
        uuid = str(getattr(props, "uuid", "")).lower().removeprefix("gpu-")
        matches = [r for r in devices if r[1].lower().removeprefix("gpu-") == uuid]
        if not matches:
            matches = [r for r in devices if r[0] == selected or r[1].startswith(selected)]
        if len(matches) != 1:
            raise RuntimeError(f"cannot identify CUDA device {selected}")
        _,self.uuid,self.name = matches[0]
        self.mutex = threading.RLock()
        self.stop = threading.Event()
        self.error = None
        self.peak = 0.
        self.minimum = float("inf")
        self.peak_reserved = self.peak_allocated = 0.
        self.poll()
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def poll(self):
        with self.mutex:
            cuda = self.torch.cuda
            free = cuda.mem_get_info(0)[0]/GIB
            procs = smi("compute-apps", "gpu_uuid,pid,used_gpu_memory")
            usage = [float(r[2])/1024 for r in procs if r[0] == self.uuid and r[1] == str(os.getpid())]
            if not usage:
                raise MemoryPressure("driver process memory unavailable")
            own = max(usage)
            reserved = cuda.memory_reserved()/GIB
            self.minimum = min(self.minimum, free)
            self.peak = max(self.peak, own)
            self.peak_reserved = max(self.peak_reserved, cuda.max_memory_reserved()/GIB)
            self.peak_allocated = max(self.peak_allocated, cuda.max_memory_allocated()/GIB)
            target = envelope(self.cap, free, own, reserved)
            self.last = dict(uuid=self.uuid, name=self.name, free_gib=free, min_free_gib=self.minimum,
                             process_gib=own, peak_process_gib=self.peak, target_gib=target, cap_gib=self.cap,
                             allocated_gib=self.peak_allocated, reserved_gib=self.peak_reserved,
                             current_reserved_gib=reserved, pid=os.getpid())
            write(self.path, self.last)
            if not fits(self.cap, free, own, reserved) or target <= 0:
                raise MemoryPressure(f"shared GPU constraints: {self.last}")
            cuda.set_per_process_memory_fraction(min(1., target/self.total), device=0)

    def watch(self):
        while not self.stop.wait(.5):
            try:
                self.poll()
            except Exception as exc:
                self.error = str(exc)
                return

    def check(self):
        if self.error:
            raise MemoryPressure(self.error)
        free = self.torch.cuda.mem_get_info(0)[0]/GIB
        if free < 10:
            raise MemoryPressure(f"real-time GPU headroom {free:.3f} GiB below 10")

    def snapshot(self):
        self.check()
        with self.mutex:
            return dict(self.last, reserved_gib=max(self.peak_reserved,self.torch.cuda.max_memory_reserved()/GIB),
                        allocated_gib=max(self.peak_allocated,self.torch.cuda.max_memory_allocated()/GIB))

    def reset_observations(self):
        with self.mutex:
            self.torch.cuda.reset_peak_memory_stats()
            self.peak_reserved = self.peak_allocated = 0.
            self.minimum = self.last["free_gib"]
            self.peak = self.last["process_gib"]

    def close(self):
        self.stop.set()
        self.thread.join(timeout=15)


def ranked(rows):
    eligible = [r for r in rows if r.get("status") == "PASS" and r.get("pairs_per_s", 0) > 0]
    result = []
    while eligible:
        maximum = max(r["pairs_per_s"] for r in eligible)
        winner = max((r for r in eligible if r["pairs_per_s"] >= .99*maximum), key=lambda r:r["micro"])
        result.append(winner)
        eligible.remove(winner)
    return result


def child(job, directory):
    directory.mkdir(parents=True, exist_ok=True)
    import uuid
    attempt = uuid.uuid4().hex
    spec = directory / "job.json"
    write(spec, dict(job, directory=str(directory), attempt=attempt))
    lease=os.environ.get("CCS_V2_RUN_FD")
    code = subprocess.run([sys.executable, "-u", "-m", PKG+".training.worker", str(spec)],
                          pass_fds=(int(lease),) if lease is not None else ()).returncode
    result = directory/"result.json"
    if not result.exists() or read(result).get("attempt")!=attempt:
        write(result,dict(status="ERROR",error=f"worker exited {code} without a receipt",attempt=attempt))
        return code or 1
    return code


def probe(job, directory):
    from experiments.lowtex_pro5000_hr_aug.training.vram_probe import dtype_failure
    dtype = job.get("requested_precision","bfloat16")
    reason = job.get("precision_reason")
    while True:
        trials = []
        for micro in CANDIDATES:
            target = directory / f"{dtype}_b{micro}"
            spec = dict(job, action="trial", start=0, end=3, total=3, micro=micro,
                        checkpointing="full", precision=dtype, fallback=reason)
            code = child(spec, target)
            row = dict(read(target/"result.json"), micro=micro, accumulation=16//micro,
                       precision=dtype, fallback=reason, exit_code=code)
            row["stable"] = code==0 and row["status"]=="PASS"
            row.setdefault("pairs_per_s",None)
            row.setdefault("memory",{})
            for field in ("allocated_gib","reserved_gib","peak_process_gib","min_free_gib"):
                row["memory"].setdefault(field,None)
            trials.append(row)
            write(directory/f"trials_{dtype}.json", trials)
            if code == 1 and row["status"] == "UNSUPPORTED_LAUNCH":
                continue
            if code and code != 75:
                if dtype == "bfloat16" and dtype_failure(row.get("error","")):
                    reason = row["error"]
                    dtype = "float16"
                    write(directory/"precision_fallback.json", dict(reason=reason))
                    break
                raise subprocess.CalledProcessError(code, ["probe", str(target)])
        else:
            choices = ranked(trials)
            if not choices:
                if all(row["status"] == "UNSUPPORTED_LAUNCH" for row in trials):
                    raise subprocess.CalledProcessError(1, ["no launchable CUDA profile", str(directory)])
                write(directory/"paused.json",dict(status="PAUSED_RESOURCE",reason="no safe measured microbatch",
                      candidates=list(CANDIDATES),trials=f"trials_{dtype}.json"))
                raise subprocess.CalledProcessError(75,["no safe measured microbatch",str(directory)])
            selected = choices[0]
            write(directory/"selected.json", dict(selected=selected, choices=choices, fallback=reason))
            print(f"[probe {job.get('model', '')} R{job['side']}] selected micro={selected['micro']} "
                  f"accumulation={selected['accumulation']} {dtype} "
                  f"{selected['pairs_per_s']:.3f} pairs/s", flush=True)
            return choices
