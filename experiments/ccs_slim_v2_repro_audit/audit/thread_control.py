"""Reproduce thread-count control on identical coordinates. The two calls use the same binary."""
from datetime import datetime, timezone
from pathlib import Path
import importlib.metadata

import cv2
import numpy as np
from tqdm import tqdm
from .common import CACHE, ON, digest, read, write, sha
from .audit_repro_diff import GROUPS, sample
from .solver import REFERENCE, solve, equal


def collect(inputs):
    binary=next(Path(cv2.__file__).parent.glob("cv2*.so"))
    fingerprint=sha(binary)
    default=cv2.getNumThreads()
    key=digest([inputs.ident["identity"],fingerprint,default,sha(__file__),inputs.ident["solver_sha"]])
    dest=CACHE/"thread_control"/(key+".json")
    if dest.is_file():
        return read(dest)
    selected=[]
    for model,domain in GROUPS:
        pairs=inputs.pairs(model,ON,domain)
        selected.extend(pairs[k] for k in sample(list(pairs)))
    changes={}
    try:
        for pair in tqdm(selected,desc="native 1 vs default OpenCV threads",mininterval=3):
            p,q,_=pair.arrays()
            cv2.setNumThreads(1)
            one=solve(pair.meta,p,q,REFERENCE)
            cv2.setNumThreads(default)
            many=solve(pair.meta,p,q,REFERENCE)
            label=pair.model+"/"+pair.domain
            rec=changes.setdefault(label,dict(pairs=0,equal=0,max_angle_difference=0.0))
            rec["pairs"]+=1
            rec["equal"]+=int(equal(one,many,0.0))
            if one is not None and many is not None:
                rec["max_angle_difference"]=max(rec["max_angle_difference"],float(np.max(np.abs(np.subtract(one,many)))))
    finally:
        cv2.setNumThreads(default)
    stamp=lambda t:datetime.fromtimestamp(t,timezone.utc).isoformat()
    try:dist=importlib.metadata.version("opencv-python-headless")
    except importlib.metadata.PackageNotFoundError:dist=None
    result=dict(library_default_threads=default,controlled_threads=1,paired=changes,binary=str(binary),
        binary_sha256=fingerprint,headless_distribution=dist,mtime_utc=stamp(binary.stat().st_mtime),
        ctime_utc=stamp(binary.stat().st_ctime),historical_runtime_binary_hash="not recorded")
    write(dest,result)
    return result
