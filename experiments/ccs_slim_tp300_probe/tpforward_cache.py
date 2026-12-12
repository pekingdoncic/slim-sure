"""Reuse verified per-pair GPU forwards without allocating CUDA in the parent."""
import fcntl
from tpbase import *
from tpmodel import match_paths,launch_forward

def stable_context(out,m,ph,gpu):
    if m!="S832":return None
    f=out/"S832_forward_identity.json";d=out/"S832_determinism.json"
    if not f.is_file() or not d.is_file():return None
    ident=read(f);rep=read(d)
    uuid=subprocess.check_output(["nvidia-smi","-i",str(gpu),"--query-gpu=uuid","--format=csv,noheader"],text=True).strip().lower().removeprefix("gpu-")
    current=read(out/"identity.json")
    kernel=Path(rep["kernel_registry"])
    if not (ident.get("protocol")==ph and ident["weights"]==OFFSHA and ident["model"]==sha(ROOT/"src/slim.py")
            and ident["config"]==sha(ROOT/"configs/cfg_outdoor_test.py") and digest({k:v for k,v in ident.items() if k!="identity"})==ident["identity"]
            and ident["gpu"].lower().removeprefix("gpu-")==uuid and kernel.is_file() and sha(kernel)==rep["kernel_registry_sha"]
            and current["protocol_sha256"]==ph and len(rep["repeats"])>=3 and all(v for _,v in rep["repeats"])):
        return None
    return ident["identity"]

def existing(out,m,r,ident):
    p,j=match_paths(out,m,r)
    if not j.is_file() or not p.is_file():return False
    d=read(j)
    if d.get("pair_id")!=r["pair_id"] or d.get("forward_identity")!=ident or d.get("blob_sha")!=sha(p):return False
    if m=="S832":
        return d.get("image_sha")==[sha(ROOT/r["image"+str(i)]) for i in (0,1)]
    return True

def ensure_forward(out,m,rows,args,ph,spec=None):
    if args.cache_only:
        return _ensure_forward(out,m,rows,args,ph,spec)
    path=BASE/"runtime"/f"gpu{args.gpu}_forward.lock"
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _ensure_forward(out,m,rows,args,ph,spec)

def _ensure_forward(out,m,rows,args,ph,spec=None):
    ident=stable_context(out,m,ph,args.gpu) if m=="S832" else digest(spec)
    good={r["pair_id"] for r in rows if ident is not None and existing(out,m,r,ident)}
    copied=[]
    smoke=BASE/"reports/smoke/tp300_smoke_01"
    if m=="S832" and args.mode=="full" and (smoke/"identity.json").is_file():
        prior=stable_context(smoke,m,ph,args.gpu)
        if prior and (ident is None or ident==prior):
            for r in rows:
                if r["pair_id"] in good or not existing(smoke,m,r,prior):continue
                for old,new in zip(match_paths(smoke,m,r),match_paths(out,m,r)):
                    atomic(new,lambda f,old=old: f.write(old.read_bytes()),True)
                copied.append(r["pair_id"]);good.add(r["pair_id"])
            if copied and not (out/"S832_forward_identity.json").is_file():
                for name in ("S832_forward_identity.json","S832_determinism.json"):
                    atomic(out/name,lambda f,name=name:f.write((smoke/name).read_bytes()),True)
    remaining=[r for r in rows if r["pair_id"] not in good]
    dump(out/(m+"_cache_reuse.json"),dict(verified_local_or_shared=len(good),copied_from_smoke=copied,remaining=len(remaining),protocol=ph))
    if not remaining:return True
    if args.cache_only:
        raise FileNotFoundError(f"--cache-only: {m} lacks {len(remaining)} verified forwards")
    # Keep stratified repeat controls for every scene, including a resume with a partially completed scene.
    if m=="S832":
        for scene in SCENES:
            if not any(str(r["scene"])==scene for r in remaining):
                remaining.append(next(r for r in rows if str(r["scene"])==scene))
        order={r["pair_id"]:i for i,r in enumerate(rows)}
        remaining.sort(key=lambda r:order[r["pair_id"]])
    return launch_forward(out,m,remaining,args,ph,spec)
