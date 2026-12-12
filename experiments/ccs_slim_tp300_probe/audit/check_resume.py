from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tpbase import *

def snapshot(out):
    return {str(p.relative_to(out)):sha(p) for d in ("forward","raw") for p in sorted((out/d).glob("*/*.npz"))}

if __name__=="__main__":
    runcheck();out=BASE/"reports/smoke/tp300_smoke_01";before=snapshot(out)
    first=out/"S832_cache_reuse.json"
    if first.is_file() and not (out/"S832_initial_cache_decision.json").is_file():
        atomic(out/"S832_initial_cache_decision.json",lambda f:f.write(first.read_bytes()),True)
    with (BASE/"audit/smoke_resume.log").open("a") as f:
        subprocess.run(["bash",str(BASE/"scripts/run_tp300_probe.sh"),"--mode","smoke","--stages","ABC","--run-id","tp300_smoke_01","--resume","--cache-only","--gpu","0","--workers","2"],check=True,stdout=f,stderr=subprocess.STDOUT)
    after=snapshot(out);cache=read(first)
    check(before==after and cache["remaining"]==0,"resume changed match or mask bytes")
    dump(out/"resume_acceptance.json",dict(status="PASS",archive_count=len(after),archive_set_sha=digest(after),gpu_forwards=cache["remaining"],reused_forward_pairs=cache["verified_local_or_shared"]))
