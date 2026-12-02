"""Join exact source cells and targets. Retain file references and per-pair numerators."""
from collections import defaultdict
from pathlib import Path
import json
import zipfile
import numpy as np
from ..common import sha

COUNTS = ("den","old_halo","new_halo","old_pool","new_pool","added","added_rank1",
          "added_strict","added_success","rescued","lost","net")


def paired(left, right, band):
    if (not np.array_equal(left["source"], right["source"]) or
        not np.array_equal(left["target"], right["target"]) or
        not np.array_equal(left["flags"] & 1, right["flags"] & 1) or
        not np.array_equal(left["threshold"], right["threshold"])):
        raise ValueError("different source cells, texture mask, threshold or GT")
    ids = left["source"]
    if len(ids) > 1 and np.any(ids[1:] <= ids[:-1]):
        raise ValueError("source IDs must be unique and sorted")
    a, b = left["flags"], right["flags"]
    group = (a & 1) == (1 if band == "lt" else 0)
    def bit(arr, k):
        return ((arr & (1 << k)) != 0) & group
    old_pool, new_pool = bit(a,2), bit(b,2)
    added = new_pool & ~old_pool
    resc, lost = bit(b,5) & ~bit(a,5), bit(a,5) & ~bit(b,5)
    values = (group,bit(a,1),bit(b,1),old_pool,new_pool,added,added&bit(b,3),added&bit(b,4),
              added&bit(b,5),resc,lost)
    out = dict(zip(COUNTS,(int(x.sum()) for x in values)))
    out["net"] = out["rescued"]-out["lost"]
    return out


def pair_index(path):
    rows = {}
    if path and path.is_file():
        with path.open() as fp:
            for line in fp:
                r = json.loads(line)
                key = str(r["scene"]), str(r["pair_id"])
                if key in rows:
                    raise ValueError(f"duplicate image pair {key}")
                if r.get("grid_file"):
                    rows[key] = path.parent/r["grid_file"]
    return rows


def conversion(label, old_path, new_path, expected):
    result, reasons = [], []
    def index(path):
        try:
            return pair_index(path)
        except (OSError,ValueError,KeyError) as exc:
            reasons.append(f"unreadable pair index {path}: {exc}")
            return {}
    a,b = index(old_path),index(new_path)
    common = set(a) & set(b) & set(expected)
    for scene,pair in sorted(common):
        left,right = a[scene,pair],b[scene,pair]
        try:
            with np.load(left,allow_pickle=False) as l, np.load(right,allow_pickle=False) as r:
                for band in ("lt","other"):
                    counts = paired(l,r,band)
                    result.append(dict(comparison=label, level="pair", scene=scene, pair_id=pair, band=band,
                                       left_grid=str(left),right_grid=str(right),**counts,
                                       recall_diff_pp=100*counts["net"]/counts["den"] if counts["den"] else None))
        except (OSError,ValueError,KeyError,zipfile.BadZipFile) as exc:
            reasons.append(f"{scene}/{pair}: {exc}")
    n = len({(r["scene"],r["pair_id"]) for r in result})
    if n != len(expected):
        reasons.append(f"paired {n}/{len(expected)} frozen MD pairs")
    for band in ("lt","other"):
        rows = [r for r in result if r["level"]=="pair" and r["band"]==band]
        groups = defaultdict(list)
        for row in rows:
            groups[row["scene"]].append(row)
        macro = []
        for scene,items in sorted(groups.items()):
            values=[r["recall_diff_pp"] for r in items if r["recall_diff_pp"] is not None]
            delta=float(np.mean(values)) if values else None
            if delta is not None:
                macro.append(delta)
            result.append(dict(comparison=label,level="scene",band=band,scene=scene,pairs=len(items),
                               **{k:sum(r[k] for r in items) for k in COUNTS},recall_diff_pp=delta))
        result.append(dict(comparison=label,level="pooled",band=band,pairs=n,expected=len(expected),
                           **{k:sum(r[k] for r in rows) if rows else None for k in COUNTS},
                           recall_diff_pp=100*sum(r["net"] for r in rows)/sum(r["den"] for r in rows)
                           if sum(r["den"] for r in rows) else None,
                           scene_equal_pp=float(np.mean(macro)) if macro else None,reason=" | ".join(reasons)))
    return result
