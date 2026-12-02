"""Registered routing, filtering, truncation and development-set selection."""
from contextlib import contextmanager
from dataclasses import dataclass,asdict
import math
import numpy as np


@dataclass(frozen=True)
class Config:
    k:int
    thr:float
    top_n:int=None
    residual:int=1

    @property
    def key(self):
        return f"k{self.k}_t{self.thr:.9g}_n{self.top_n or 'all'}_r{self.residual}"

    def record(self):
        return dict(asdict(self),key=self.key)


def thresholds(default):
    if not math.isfinite(default) or not 0<=default<=1:
        raise ValueError("default threshold outside relative-score domain")
    out=[]
    for factor in (.5,1,1.5,2,3,4):
        raw=default*factor
        val=min(raw,1.)
        reason="relative score cannot exceed 1; strict > rejects every candidate" if raw>1 else ""
        if any(x["effective"]==val for x in out):
            reason=(reason+"; " if reason else "")+"duplicate effective setting"
        out.append(dict(multiplier=factor,requested=raw,effective=val,reason=reason))
    return out


def top_indices(scores,n):
    scores=np.asarray(scores)
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite match confidence")
    if n is None or len(scores)<=n:
        return np.arange(len(scores))
    if n<=0:
        raise ValueError("top_n must be positive")
    return np.argsort(-scores,kind="stable")[:n]


@contextmanager
def applied(model,config):
    old=model.core.coarse_match_thres
    old_k=model.cfg.get("router_topk")
    handle=None
    try:
        if model.router is not None:
            if model.router.cfg is not model.cfg:
                raise ValueError("unverified router configuration binding")
            model.cfg["router_topk"]=config.k
        model.core.coarse_match_thres=config.thr
        if config.residual==0:
            if model.graph is None:
                raise ValueError("LHG residual ablation requires a graph")
            handle=model.graph.out.register_forward_hook(lambda _m,_args,v:v*0)
        elif config.residual!=1:
            raise ValueError("unregistered residual coefficient")
        yield
    finally:
        model.core.coarse_match_thres=old
        if model.router is not None:
            model.cfg["router_topk"]=old_k
        if handle is not None:
            handle.remove()


def eligible(rows):
    return [r for r in rows if r.get("complete") and r.get("comparable",True) and r.get("residual")==1
            and set(r.get("stages",())) & {"A","B","C"} and not r.get("oracle")
            and r.get("md_auc10") is not None and r.get("tp_auc10") is not None]


def pick_b(rows,default_md):
    rows=[r for r in eligible(rows) if r["k"]!=16 and "A" in r["stages"]]
    if not rows:
        return None
    ok=[r for r in rows if r["md_auc10"]>=default_md-.5]
    if ok:
        return min(ok,key=lambda r:(-r["tp_auc10"],-r["md_auc10"],r["k"]))
    return min(rows,key=lambda r:(-r["md_auc10"],-r["tp_auc10"],r["k"]))


def rank(r):
    ms=r.get("median_ms")
    return (-r["tp_auc10"],-r["md_auc10"],ms if ms is not None else math.inf,r["k"],r["thr"],
            r.get("top_n") is not None,-(r.get("top_n") or 0))


def pick(rows,default_md,latency_limit=None):
    ok=[r for r in eligible(rows) if r["md_auc10"]>=default_md-.5]
    if latency_limit is not None:
        ok=[r for r in ok if r.get("median_ms") is not None and r["median_ms"]<=latency_limit]
    return min(ok,key=rank,default=None)


def pick_c(rows,default_md):
    subset=eligible(rows)
    return pick(subset,default_md) or min(subset,key=lambda r:(-r["md_auc10"],*rank(r)),default=None)


def pareto(rows):
    measured=[r for r in eligible(rows) if r.get("median_ms") is not None]
    def dominates(a,b):
        v=(a["tp_auc10"]-b["tp_auc10"],a["md_auc10"]-b["md_auc10"],b["median_ms"]-a["median_ms"])
        return min(v)>=0 and max(v)>0
    return {r["key"] for r in measured if not any(dominates(q,r) for q in measured)}
