"""Pair-addressed HDF5 matcher for a verified first-stage integration."""
from pathlib import Path
import numpy as np
from access_policy import relative
from common import BASE, digest, inside
from eval_pipelines.cache_io import reverse, verify

class OfflineH5Matcher:
    def __init__(self,path,rows,infer_hash,environment,*,access=None):
        path=inside(path)
        if access is None:
            if not path.is_relative_to(inside(BASE/"work")): raise PermissionError("synthetic files belong under work")
        else: access.select(rows)
        self.data=verify(path,rows,infer_hash,environment)
        self.keys={tuple(r["paths"]):r["id"] for r in rows}

    def match(self,source,target,*,mode,stride,allow_reverse=False):
        source,target=relative(source),relative(target)
        if mode not in ("DF_NATIVE","DF_UNIFIED") or not isinstance(stride,int) or stride<1: raise ValueError("unknown mode/stride")
        reversed_pair=False
        if (source,target) in self.keys: meta,a=self.data[self.keys[source,target]]
        elif allow_reverse and (target,source) in self.keys:
            meta,a=reverse(*self.data[self.keys[target,source]],allow=True); reversed_pair=True
        else: raise KeyError((source,target))
        if mode=="DF_NATIVE":
            if "coarse_kpts0" not in a or meta.get("coarse_stage")!="native_coarse":
                raise LookupError("NOT_APPLICABLE: original native coarse points missing")
            if meta["coarse_stride"]!=stride: raise ValueError("native stride mismatch")
            p,q,score=a["coarse_kpts0"],a["coarse_kpts1"],a.get("coarse_conf")
        else:
            p,q=(np.floor(a[k].astype(float)/stride+.5)*stride for k in ("mkpts0","mkpts1"))
            if len(p):
                ix=np.lexsort((a["native_idx"],-a["mconf"])) if "mconf" in a else np.argsort(a["native_idx"],kind="stable")
                _,first=np.unique(np.column_stack((p,q))[ix],axis=0,return_index=True)
                chosen=np.sort(ix[first])
            else: chosen=np.empty(0,np.int32)
            p,q=p[chosen],q[chosen]
            score=a["mconf"][chosen] if "mconf" in a else None
        return dict(source=source,target=target,mkpts0=np.asarray(p,np.float32),mkpts1=np.asarray(q,np.float32),
                    mconf=score,match_stage=mode,stride=stride,coordinate_scale="original_pixels",reverse_reuse=reversed_pair)

    def first_stage(self,images,ordered_pairs,*,mode,stride,allow_reverse=False):
        images=list(map(relative,images))
        if len(images)!=len(set(images)): raise ValueError("duplicate bag image")
        pairs=list(ordered_pairs)
        if any(a==b or a not in images or b not in images for a,b in pairs): raise ValueError("unregistered bag image ID")
        return [self.match(a,b,mode=mode,stride=stride,allow_reverse=allow_reverse) for a,b in pairs]

def backend_status(access):
    from access_policy import registered
    from common import config
    path=registered(access.roots["repos"],config("methods")["environment_candidates"]["DF-SfM"]["repo"])
    return dict(status="UNVERIFIED_API" if path.is_dir() else "BLOCKED_DEPENDENCY",repo=str(path),match_stages=["DF_NATIVE","DF_UNIFIED"],
                next_verification="Inspect installed first-stage matcher entry and two native refinement rounds on a synthetic bag",
                before_refinement="NOT_RUN",after_two_rounds="NOT_RUN",tp_grid=4,eth_grid=8)
