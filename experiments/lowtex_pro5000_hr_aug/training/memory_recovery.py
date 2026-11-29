"""Retry memory-limited stages in fresh processes, outside the CUDA context."""
import os
import subprocess
import sys
import time
from pathlib import Path

from ..utils.run_io import PKG, append, now, read, write

MEMORY_EXIT = 75


def fallback(micro, checkpointing):
    if micro is None:
        return micro, checkpointing
    if micro > 1:
        return micro // 2, checkpointing
    return 1, "full"


def wait_for_gpu(job, delay, attempt, profile):
    report = Path(job["report"])
    deadline = time.monotonic() + delay
    while True:
        try:
            row = subprocess.check_output(
                ["nvidia-smi", "-i", str(job["options"]["gpu"]), "--query-gpu=memory.free,memory.total,utilization.gpu",
                 "--format=csv,noheader,nounits"], text=True, timeout=15
            ).strip().split(",")
        except subprocess.TimeoutExpired:
            write(report/"gpu_memory.json", dict(status="WAITING_FOR_TELEMETRY", time=now(),
                  stage=job["action"], attempt=attempt, **profile))
            time.sleep(5)
            continue
        free, total, utilization = (float(v.strip()) for v in row)
        write(report/"gpu_memory.json", dict(status="WAITING_FOR_GPU", time=now(), stage=job["action"],
              free_gib=free/1024, total_gib=total/1024, utilization=utilization, attempt=attempt, **profile))
        if time.monotonic() >= deadline and free/1024 >= 7:
            return
        time.sleep(5)


def supervise(path, job):
    directory = Path(job["directory"])
    state_file = directory / ("memory_retry_" + Path(path).stem + ".json")
    prior = read(state_file) if state_file.exists() else {}
    micro = job.get("micro") if job["action"] == "train" else None
    ck = job.get("checkpointing") if micro is not None else None
    if prior.get("identity") == job["identity"]:
        micro, ck = prior["micro"], prior["checkpointing"]
    attempt = int(prior.get("attempt", 0)) if prior.get("identity") == job["identity"] else 0
    while True:
        env = dict(os.environ, SLIM_MEMORY_ATTEMPT=str(attempt))
        if micro is not None:
            env.update(SLIM_ACTIVE_MICRO=str(micro), SLIM_ACTIVE_CHECKPOINTING=ck)
        result = subprocess.run([sys.executable, "-m", PKG+".training.worker", str(path), "--attempt"], env=env)
        if result.returncode != MEMORY_EXIT:
            return result.returncode
        attempt += 1
        previous = (micro, ck)
        micro, ck = fallback(micro, ck)
        profile = dict(micro=micro, checkpointing=ck)
        record = dict(identity=job["identity"], time=now(), action=job["action"], attempt=attempt, **profile)
        write(state_file, record)
        append(Path(job["report"])/"memory_events.jsonl", dict(record, directory=str(directory), previous=previous))
        delay = 10 if previous != (micro, ck) else min(180, 15 * 2**min(attempt-1, 4))
        print(f"GPU memory retry {attempt}: {previous} -> {(micro, ck)}; worker released, waiting at least {delay}s", flush=True)
        wait_for_gpu(job, delay, attempt, profile)
