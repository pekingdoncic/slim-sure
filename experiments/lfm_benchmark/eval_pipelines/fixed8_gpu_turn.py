"""Serialize this run's two GPU workloads while respecting the approved pre-existing job."""
from contextlib import contextmanager
import fcntl
import os
import subprocess
import time

@contextmanager
def gpu_turn(out, request):
    policy=request["shared_gpu_exception"]
    with (out/"shared_gpu_owner.lock").open("a") as fd:
        fcntl.flock(fd,fcntl.LOCK_EX)
        while True:
            lines=subprocess.check_output(["nvidia-smi","--id="+policy["device"],"--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True)
            others={int(x.strip()) for x in lines.splitlines() if x.strip()}-{int(policy["existing_pid"]),os.getpid()}
            free=int(subprocess.check_output(["nvidia-smi","--id="+policy["device"],"--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True).strip())
            if not others and free>=(policy["reserved_free_gib"]+6)*1024:
                break
            time.sleep(15)
        try:
            yield
        finally:
            fcntl.flock(fd,fcntl.LOCK_UN)
