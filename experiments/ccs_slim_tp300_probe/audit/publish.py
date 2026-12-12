"""Run final acceptance on the server and record the repository comparison."""
from pathlib import Path
import os
import subprocess
import sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent));sys.path.insert(0,str(here))
from tpbase import *
from finalize import finalize
from code_provenance import check_sources
def main():
    runcheck()
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="","publication must be CPU only")
    runs=[]
    for mode in ("smoke","full"):
        out=BASE/"reports"/mode/("tp300_"+mode+"_01")
        finalize(out)
        check_sources(out)
        ident=read(out/"identity.json")
        upstream={k:v for k,v in ident["source_sha256"].items() if not (ROOT/k).is_relative_to(BASE)}
        for k,h in {**upstream,**ident["audited_entries"]}.items():check(sha(ROOT/k)==h,"upstream read-only verification "+k)
        for w in ident["weights"].values():check(sha(w["path"])==w["sha256"],"weights changed")
        cache=csvin(out/"cache_audit.csv")
        for row in cache:
            if row["status"]!="VERIFIED":continue
            p=ROOT/row["receipt"]
            check(sha(p)==row["receipt_sha"] and sha(p.with_suffix(".npz"))==row["npz_sha"],"upstream match receipt/data changed")
        runs.append(out)
    # git status sees this audit's own outputs on subsequent calls.
    before=(BASE/"audit/git_before.txt").read_bytes()
    after=subprocess.check_output(["git","status","--short","--untracked-files=all"],cwd=ROOT)
    atomic(BASE/"audit/git_after.txt",lambda f:f.write(after),True)
    prefix=str(BASE.relative_to(ROOT))+"/"
    outside=lambda data:sorted(x for x in data.decode().splitlines() if prefix not in x)
    a,b=outside(after),outside(before)
    result=dict(outside_identical=a==b,before_lines=len(before.splitlines()),after_lines=len(after.splitlines()),
        outside_added=sorted(set(a)-set(b)),outside_removed=sorted(set(b)-set(a)),input_receipts_and_blobs_verified=sum(1 for r in csvin(runs[1]/"cache_audit.csv") if r["status"]=="VERIFIED"),
        source_and_weight_hashes_verified=True,git_head=subprocess.check_output(["git","rev-parse","HEAD"],text=True,cwd=ROOT).strip())
    dump(BASE/"audit/git_comparison.json",result)
    for out in runs:dump(out/"workspace_check.json",result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=="__main__":main()
