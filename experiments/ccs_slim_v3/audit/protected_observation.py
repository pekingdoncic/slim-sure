"""Attribute concurrent changes in the protected repository to their pre-existing writers."""
import argparse
import hashlib
import os
import subprocess
import time
from pathlib import Path

from experiments.lowtex_pro5000_hr_aug.utils.run_io import read,write
from experiments.ccs_slim_v3.training.options import EXP


ROOTS=("experiments/lowtex_e2e_v1","experiments/lowtex_pro5000_hr_aug","experiments/ccs_slim_v2",
       "experiments/ccs_slim_v2_diag","src","configs","utils","ckpt")
V2=Path("experiments/ccs_slim_v2")
WRITERS={V2/"outputs/diagnostics/capacity60_v2_medium_01/state.json":("controller_pid","capacity_driver.py"),
         V2/"outputs/diagnostics/speed_v2_medium_01/arms/p3_v2/R1024/full_1/attempt_01/memory.json":("pid","measure.py")}


def process_owner(root,file,field,module,cutoff):
    pid=int(read(file)[field]);proc=Path("/proc")/str(pid)
    argv=[os.fsdecode(v) for v in (proc/"cmdline").read_bytes().split(b"\0") if v]
    expected=str(root/V2/"audit/speed_validation"/module)
    if expected not in argv:raise ValueError(f"unverified external writer for {file}")
    stat=(proc/"stat").read_text().rsplit(")",1)[1].split()
    boot=int(next(v.split()[1] for v in Path("/proc/stat").read_text().splitlines() if v.startswith("btime ")))
    start=boot+int(stat[19])/os.sysconf("SC_CLK_TCK")
    if start>=cutoff:raise ValueError(f"writer started during the v3 task: {file}")
    return dict(pid=pid,ppid=int(stat[1]),started_epoch=start,source=expected,
                reported_pid_field=field,mtime_ns=file.stat().st_mtime_ns)


def snapshot(root):
    before=EXP/"audit/before.protected";cutoff=before.stat().st_mtime
    def entries(*spec):
        return subprocess.check_output(["find",*ROOTS,*spec],cwd=root).splitlines()
    changed={Path(os.fsdecode(p)) for p in entries("-not","-type","d","-cnewer",str(before),"-print")}
    dirs={Path(os.fsdecode(p)) for p in entries("-type","d","-cnewer",str(before),"-print")}
    if changed!=set(WRITERS) or dirs!={f.parent for f in changed}:
        raise ValueError(f"unattributed changes in protected paths: files={changed}, dirs={dirs}")
    if any((root/f).stat().st_ctime>cutoff for f in ("train.py","test.py")):
        raise ValueError("protected root entry changed")
    if subprocess.check_output(["git","rev-parse","HEAD"],cwd=root).strip()!=(EXP/"audit/before.head").read_bytes().strip():
        raise ValueError("repository HEAD changed")
    writers={str(f):process_owner(root,root/f,*WRITERS[f],cutoff) for f in changed}
    tracked=subprocess.check_output(["git","diff","HEAD","--name-only","--",*ROOTS,"train.py","test.py"],cwd=root)
    if tracked.strip():raise ValueError("protected tracked file differs from baseline")
    listing=entries("-type","f","-printf","%p\t%s\t%T@\n")
    stable=[line for line in listing if Path(os.fsdecode(line.split(b"\t",1)[0])) not in changed]
    return dict(epoch=time.time(),cutoff_epoch=cutoff,writers=writers,stable_files=len(stable),
                stable_metadata_sha256=hashlib.sha256(b"\n".join(sorted(stable))+b"\n").hexdigest(),
                changed_directories=sorted(map(str,dirs)),protected_tracked_diff=[])


def verify(run):
    root=EXP.parents[1]
    first=read(run/"engineering_replay/protected_observation_start.json")
    last=snapshot(root)
    if (first["stable_metadata_sha256"]!=last["stable_metadata_sha256"] or
            any(first["writers"][k]["pid"]!=v["pid"] or first["writers"][k]["mtime_ns"]>=v["mtime_ns"]
                for k,v in last["writers"].items())):
        raise ValueError("independent protected-tree samples do not confirm the concurrent writers")
    evidence=dict(status="VERIFIED_EXTERNAL_UPDATES",original_digest=(EXP/"audit/before.protected").read_text().strip(),
                  observed_digest=(EXP/"audit/after.protected").read_text().strip(),first=first,last=last,
                  limit="Original aggregate metadata differs; both v2 telemetry files continued changing in an independent observation window.")
    write(run/"protected_writes.json",evidence)
    return evidence


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("run",type=Path)
    args=parser.parse_args()
    dst=args.run/"engineering_replay/protected_observation_start.json"
    if not dst.exists():write(dst,snapshot(EXP.parents[1]))
