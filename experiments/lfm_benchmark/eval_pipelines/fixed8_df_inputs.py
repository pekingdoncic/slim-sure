"""Build the DF-SfM fork's HDF5 keypoint and match inputs from verified fixed8 shards."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import h5py
import numpy as np
from common import digest, dump, inside, read_json, sha
from eval_pipelines import cache_io
from eval_pipelines.fixed8_multiview import datafile
from fixed8_benchmark import path_from

class SceneInputs:
    def __init__(self, out, domain):
        self.out, self.domain = out, domain
        source = out / (domain + "_inputs.json")
        receipt = read_json(out / (domain + "_schedule.json"))
        if sha(source) != receipt["file_sha256"]:
            raise ValueError("input schedule mismatch")
        self.archive = read_json(source)
        self.rows = self.archive["rows"]
        self.binding = read_json(out / (domain + "_binding.json"))
        if digest(self.archive) != self.binding["input_digest"]:
            raise ValueError("model cache belongs to a different schedule")
        self.folder = path_from(out, domain, self.binding)
        self.chunk = lru_cache(maxsize=24)(self.read_chunk)

    def read_chunk(self, block):
        rows = self.rows[20*block:20*block+20]
        return cache_io.verify(self.folder/f"part_{block:04d}.h5", rows,
                               self.binding["infer_hash"], self.binding["environment_hash"])

    def ready(self, unit):
        blocks = {i//20 for i in unit["pair_ordinals"]}
        return all(cache_io.receipt_path(self.folder/f"part_{i:04d}.h5").is_file() for i in blocks)

    def export(self, unit, directory):
        directory = inside(directory)
        marker = directory/"df_input.json"
        if marker.exists():
            receipt = read_json(marker)
            if receipt["infer_hash"] != self.binding["infer_hash"] or receipt["unit_digest"] != digest(unit):
                raise ValueError("coarse input identity changed")
            for file, expected in receipt["bytes_sha256"].items():
                if sha(directory/file) != expected:
                    raise ValueError("coarse HDF5 changed")
            return marker
        directory.mkdir(parents=True, exist_ok=True)
        stride = 4 if self.domain == "tp" else 8
        images = unit["images"]
        actual = [str(datafile(self.domain, n)) for n in images]
        names = [Path(n).name for n in images]
        if len(set(names)) != len(names):
            raise ValueError("ambiguous DF-SfM image basename")
        cells = {n: [] for n in names}
        edges = []
        native_total = 0
        for (ai, bi), ordinal in zip(combinations(range(len(images)),2), unit["pair_ordinals"], strict=True):
            row = self.rows[ordinal]
            mapped = unit.get("canonical",{})
            if row["paths"] != [mapped.get(images[j],images[j]) for j in (ai,bi)]:
                raise ValueError("directed pair mismatch")
            _, arr = self.chunk(ordinal//20)[row["id"]]
            packed = []
            for k in ("mkpts0","mkpts1"):
                grid = np.floor(arr[k].astype(np.float64)/stride + .5).astype(np.int64)
                if np.any(grid < 0) or np.any(grid >= 2**31):
                    raise ValueError("grid point exceeds integer packing")
                packed.append((grid[:,0]<<32) | grid[:,1])
            x,y = packed
            order = np.lexsort((arr["native_idx"],-arr["mconf"]))
            _,first = np.unique(np.column_stack((x,y))[order],axis=0,return_index=True)
            keep = np.sort(order[first])
            x,y = x[keep],y[keep]
            a,b = names[ai],names[bi]
            cells[a].append(x); cells[b].append(y)
            edges.append((a,b,x,y))
            native_total += len(order)
        unique = {n:np.unique(np.concatenate(v)) for n,v in cells.items()}
        fpath,mpath = directory/"keypoints.h5",directory/"matches.h5"
        for path in (fpath,mpath):
            if path.exists():
                raise FileExistsError(f"incomplete unit; requires fresh attempt: {path}")
        with h5py.File(fpath,"x") as features, h5py.File(mpath,"x") as matches:
            for n, keys in unique.items():
                coords = np.column_stack((keys>>32,keys & 0xffffffff)).astype(np.float32)*stride
                features.create_dataset(n,data=coords,compression="lzf")
            for a,b,x,y in edges:
                ids = np.vstack((np.searchsorted(unique[a],x),np.searchsorted(unique[b],y))).astype(np.uint32)
                matches.create_dataset(a+" "+b,data=ids,compression="lzf")
        value = dict(dataset=self.domain, scene=unit["scene"],bag=unit.get("bag"),images=actual,
                     directed_pairs=len(edges),valid_native=native_total,
                     deduplicated_grid_matches=sum(len(x) for a,b,x,y in edges),
                     keypoints=sum(map(len,unique.values())),stage="DF_UNIFIED",stride=stride,
                     infer_hash=self.binding["infer_hash"],unit_digest=digest(unit),
                     bytes_sha256={v.name:sha(v) for v in (fpath,mpath)})
        dump(marker,value)
        return marker
