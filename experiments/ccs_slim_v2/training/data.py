"""Build the v1 training visit table without opening any sealed manifest or image."""
from pathlib import Path
import numpy as np
from experiments.lowtex_pro5000_hr_aug.data.dataset_adapter import index_path, manifest
from ..common import OLD, atomic_path, lock, maybe, read, sha, write


def prepare(base, cache):
    pool = manifest("train_pool")
    dev = manifest("megadepth_dev_pairs")
    if set(r["scene"] for r in dev) & set(b["scene"] for b in pool["bins"]):
        raise ValueError("overlap between training and development")
    bins = pool["bins"]
    official = base/"index/trainvaltest_list/train_list.txt"
    if sha(official) != pool["split_sha256"] or set(official.read_text().split()) != {b["bin"] for b in bins}:
        raise ValueError("official train_list differs from freeze")
    for b in bins:
        if sha(index_path(base, b["bin"])) not in (b["local_layout_sha256"], b["original_sha256"]):
            raise ValueError(f"unrecognized training index {b['bin']}")
    spec = dict(root=str(base), pool=sha(OLD/"manifests/train_pool.json"))
    with lock(cache/"prepare.lock"):
        record = maybe(cache/"tables.json")
        if record.get("spec") == spec and all((cache/(b["bin"]+".npy")).is_file() and
                record.get("tables",{}).get(b["bin"]) == sha(cache/(b["bin"]+".npy")) for b in bins):
            return
        build_tables(base, cache, pool)
        write(cache/"tables.json", dict(spec=spec, tables={b["bin"]:sha(cache/(b["bin"]+".npy")) for b in bins}))


def build_tables(base, cache, pool):
    bins = pool["bins"]
    offset = 0
    for scene in pool["scenes"]:
        members = [b for b in bins if b["scene"] == scene["scene"]]
        packed, numbers = {}, {}
        for b in members:
            name = b["bin"]
            idx = index_path(base,name)
            if sha(idx) not in (b["local_layout_sha256"],b["original_sha256"]):
                raise ValueError(f"unknown index {idx}")
            with np.load(idx,allow_pickle=True) as z:
                paths = z["image_paths"]
                mapping = np.array([numbers.setdefault(str(v),len(numbers)) if v is not None else -1 for v in paths])
                rows = np.asarray([r[0] for r in z["pair_infos"] if r[1]>0],np.int32)
            if len(rows)!=b["legal_rows"] or (mapping[rows]<0).any():
                raise ValueError(name)
            pairs = np.sort(mapping[rows],axis=1)
            packed[name] = ((pairs[:,0].astype(np.int64)<<32) | pairs[:,1],rows)
        unique = np.unique(np.concatenate([v[0] for v in packed.values()]))
        if len(unique)!=scene["unique_unordered"]:
            raise ValueError(f"physical identities changed in {scene}")
        for name,(keys,frames) in packed.items():
            table = np.column_stack((frames,offset+np.searchsorted(unique,keys))).astype(np.int32)
            with atomic_path(cache/(name+".npy")) as tmp, tmp.open("wb") as f:
                np.save(f,table)
        offset += len(unique)
    if offset != pool["unique_unordered"]:
        raise ValueError("physical pair count")


