"""Detached, restartable diagnostics. The waiting controller uses only Python's standard library."""
from dataclasses import dataclass
from typing import Callable
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from study import FORMAL, OUT, REPO, RUN, arm_dir, gate, now, plan, read, write

HERE=Path(__file__).resolve().parent


def render():
    subprocess.run([sys.executable, str(HERE/"report.py")], cwd=REPO, check=True)


def state(status, *, output=OUT, **fields):
    write(output/"state.json",dict(status=status,updated=now(),controller_pid=os.getpid(),formal=RUN,**fields))


def await_formal():
    previous=None
    while True:
        reason=gate()
        if not reason:
            return
        live=read(FORMAL/"live_status.json") if (FORMAL/"live_status.json").is_file() else {}
        state("WAITING_FOR_FORMAL",reason=reason,formal_step=live.get("step"),model=live.get("model"),
              side=live.get("resolution"),gpu_workers=0)
        if previous!=reason:
            print(now(),reason,flush=True);render()
        previous=reason
        time.sleep(60)


def worker_env(output=OUT):
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="0",CUDA_DEVICE_ORDER="PCI_BUS_ID",
             PYTHONPATH=str(REPO),PYTHONUNBUFFERED="1",PYTHONDONTWRITEBYTECODE="1",
             PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    for key,suffix in (("TMPDIR","tmp"),("TORCH_HOME","torch"),("CUDA_CACHE_PATH","cuda"),
                       ("TORCH_EXTENSIONS_DIR","extensions"),("TORCHINDUCTOR_CACHE_DIR","inductor"),
                       ("XDG_CACHE_HOME","xdg"),("MPLCONFIGDIR","mpl"),("TRITON_CACHE_DIR","triton")):
        folder=output/".cache"/suffix
        folder.mkdir(parents=True,exist_ok=True);env[key]=str(folder)
    return env


def stop_owned(child):
    if child.poll() is None:
        try:
            os.killpg(child.pid,signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try: os.killpg(child.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            child.wait()


@dataclass(frozen=True)
class ArmQueue:
    output: Path
    worker: Path
    directory: Callable
    wait_for_slot: Callable
    priority: Callable
    render: Callable


DEFAULT = ArmQueue(OUT, HERE/"measure.py", arm_dir, await_formal, lambda pid: gate(), render)


def run_arm(model,side,variant,repeat,lease_fd, *, queue=DEFAULT, extra_fds=()):
    d=queue.directory(model,side,variant,repeat)
    if (d/"outcome.json").is_file():
        ptr=read(d/"outcome.json")
        if (d/ptr["attempt"]/"result.json").is_file():
            return
    d.mkdir(parents=True,exist_ok=True)
    temporary_failures=0
    while True:
        queue.wait_for_slot()
        existing=[int(x.name.split("_")[1]) for x in d.glob("attempt_*") if x.is_dir()]
        attempt=max(existing,default=0)+1
        a=d/f"attempt_{attempt:02d}"
        cmd=[sys.executable,"-u",str(queue.worker),model,str(side),variant,str(repeat),str(attempt)]
        state("MEASURING",output=queue.output,model=model,side=side,variant=variant,repeat=repeat,attempt=attempt)
        print(now(),"start",model,side,variant,repeat,attempt,flush=True)
        reason=None
        with (d/f"launch_{attempt:02d}.log").open("a") as log:
            child=subprocess.Popen(cmd,cwd=REPO,env=worker_env(queue.output),stdout=log,stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL,start_new_session=True,pass_fds=(lease_fd,*extra_fds))
            try:
                while child.poll() is None:
                    try: child.wait(timeout=4)
                    except subprocess.TimeoutExpired:
                        reason=queue.priority(child.pid)
                        if reason:
                            stop_owned(child)
                            break
            finally:
                stop_owned(child)
        if reason or child.returncode==76:
            write(a/"yielded.json",dict(time=now(),reason=reason or "worker yielded before committing the trial"))
            time.sleep(20)
            continue
        f=a/"result.json"
        if not f.exists():
            write(f,dict(status="ERROR",error=f"worker exited {child.returncode} without a result",time=now()))
        result=read(f)
        if result["status"]=="RESOURCE_PRESSURE" and "out of memory" not in result.get("error","").lower() and temporary_failures<2:
            temporary_failures+=1
            time.sleep(60)
            continue
        write(d/"outcome.json",dict(attempt=a.name,status=result["status"],exit_code=child.returncode))
        print(now(),result["status"],flush=True)
        queue.render()
        return


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"controller.lock").open("a") as handle:
        try:
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print("Existing diagnostic controller owns this study.")
            return
        if read(OUT/"cpu_validation.json")["status"]!="PASS":
            raise RuntimeError("CPU checks have not passed")
        signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
        try:
            await_formal()
            for action in plan():
                run_arm(*action,lease_fd=handle.fileno())
            results=[read(arm_dir(*action)/"outcome.json")["status"] for action in plan()]
            state("GPU_MEASUREMENTS_COMPLETE" if all(x=="PASS" for x in results) else "GPU_COMPLETE_WITH_GAPS",
                  passed=results.count("PASS"),total=len(results),dual_gpu="SECOND_DEVICE_UNAVAILABLE")
            render()
        except Exception as e:
            state("CONTROLLER_ERROR",error=str(e))
            render()
            raise


if __name__=="__main__":
    main()
