"""Inspect completed strace file operations for writes outside the reserved server directory."""
from collections import Counter
from pathlib import Path
import re
from archive import BASE, REPO, check, sha, write


def audit(trace,output):
    counts=Counter(); paths=set(); outside=[]; interleaved=0
    for line in trace.open():
        if " <unfinished ...>" in line or "resumed>" in line:
            interleaved+=1;continue
        if " = -1" in line:continue
        m=re.search(r'\b(openat2?|open|creat|mkdirat?|mkdir|rename(?:at2?)?|unlink(?:at)?|symlink(?:at)?|link(?:at)?|rmdir|truncate|chmod|chown|utimensat)\(',line)
        if not m:continue
        if m[1].startswith("open") and not re.search(r'O_(?:WRONLY|RDWR|CREAT|TRUNC|APPEND)',line):continue
        counts[m[1]]+=1
        for entry in re.finditer(r'(?:(?:AT_FDCWD|-?\d+)<([^>]+)>,\s*)?"([^"]+)"',line):
            prefix=Path(entry[1]) if entry[1] else REPO
            p=Path(entry[2])
            p=(prefix/p).resolve() if not p.is_absolute() else p.resolve()
            if str(p)=="/dev/null":continue
            if not p.is_relative_to(BASE):outside.append(str(p))
            paths.add(str(p))
    check(not interleaved,"manually resolve interleaved syscalls before certifying")
    check(not outside,"unexpected successful write intent: "+str(outside))
    record=dict(status="PASS",trace_sha256=sha(trace),successful_write_operations=dict(counts),
        distinct_paths=len(paths),protected_directory_write_operations=len(outside),interleaved=interleaved,
        scope="quick process tree only; Medium is outside this trace; includes report packaging and verification")
    write(output,record)
    return record


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("trace",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args();print(audit(args.trace,args.output))
