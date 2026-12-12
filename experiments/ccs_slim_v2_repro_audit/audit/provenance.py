"""Check frozen source and selected P4 configuration using development-run provenance."""
import hashlib
import json
import subprocess
from pathlib import Path

import torch
from .common import ROOT, read, sha


def frozen_source(inputs):
    package=ROOT/"experiments/lowtex_pro5000_hr_aug"
    manifests=package/"manifests"
    registry=read(manifests/"hashes.json")
    files=[]
    for directory in ("configs","models","losses","data","utils","training","evaluation","tests","scripts"):
        files += [p for p in (package/directory).rglob("*") if p.is_file() and p.suffix in {".py",".sh",".yaml",".ini",".json"}]
    for directory in ("src","configs","utils"):
        files += list((ROOT/directory).rglob("*.py"))
    files.append(package/"protocol_pro5000.md")
    # Substitute already registered manifest digests; never open a sealed dataset or pair manifest.
    sources={str(p.relative_to(ROOT)):sha(p) for p in files}
    for p in manifests.glob("*.json"):
        name=str(p.relative_to(ROOT))
        if p.stem in registry:
            sources[name]=registry[p.stem]["sha256"]
        elif p.name=="hashes.json":
            sources[name]=sha(p)
        elif p.name=="official_megadepth_indices.json":
            data=subprocess.run(["git","cat-file","blob","HEAD:"+name],cwd=ROOT,capture_output=True)
            if data.returncode==0:
                sources[name]=hashlib.sha256(data.stdout).hexdigest()
        else:
            raise ValueError("Unregistered manifest in the historical source definition: "+name)
    combined=hashlib.sha256(json.dumps(sources,sort_keys=True,default=str).encode()).hexdigest()
    ck=Path(read(inputs.v2/"selection.json")["p4_v2"]["path"])
    checkpoint=torch.load(ck,map_location="cpu",weights_only=False)
    science=inputs.run["science"]["configs"]["p4_v2"]
    job=read(ck.parent/"job.json")["cfg"]
    cfg=checkpoint["config"]
    return dict(p2_source=combined,p2_frozen=inputs.freeze["source"],p2_match=combined==inputs.freeze["source"],
                p2_files=len(sources),p4_step=checkpoint["step"],p4_config_fields=len(science),
                p4_all_configs_equal=science==job==cfg,p4_solver_matches=inputs.run["science"]["solver_sha"]==inputs.ident["solver_sha"])
