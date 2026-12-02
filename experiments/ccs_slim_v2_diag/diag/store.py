"""Checksummed per-pair commits. Data files precede the JSON commit and survive interruption."""
import os
import tempfile
from pathlib import Path
import numpy as np
from .protocol import sha,digest,read,receipt,verified


def blob(path,arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix=".npz",delete=False) as f:
        tmp=Path(f.name)
        try:
            np.savez_compressed(f,**arrays)
            f.flush();os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True);raise
    os.replace(tmp,path)


class PairStore:
    def __init__(self,d,identity):
        self.d=Path(d)
        self.identity=identity

    def path(self,domain,row):
        return self.d/domain/digest([str(row["scene"]),str(row["pair_id"])])

    def get(self,domain,row):
        p=self.path(domain,row)
        j=p.with_suffix(".json")
        if not verified(j,self.identity):return None
        try:
            result=read(j)["payload"]
            f=p.with_suffix(".npz")
            if result.get("blob") and (not f.is_file() or sha(f)!=result["blob"]):return None
            if (result["row"]["scene_id"],result["row"]["pair_id"])!=(str(row["scene"]),str(row["pair_id"])):return None
            return result
        except (ValueError,KeyError,OSError):return None

    def save(self,domain,row,record,meta=None,arrays=None):
        p=self.path(domain,row)
        f=p.with_suffix(".npz")
        if arrays is not None:blob(f,arrays)
        data=dict(row=record,meta=meta,blob=sha(f) if arrays is not None else None)
        receipt(p.with_suffix(".json"),self.identity,data)
        return data

    def arrays(self,domain,row):
        with np.load(self.path(domain,row).with_suffix(".npz"),allow_pickle=False) as z:
            return {k:z[k] for k in z.files}
