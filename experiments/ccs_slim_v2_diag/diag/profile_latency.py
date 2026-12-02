"""Disjoint device-stream intervals and paired, additive attribution."""
from collections import defaultdict
from contextlib import contextmanager,ExitStack
from functools import wraps
from time import perf_counter
from unittest.mock import patch
import numpy as np

STAGES=("backbone","ccfi","bbr_routing_dedup","bbr_sparse_logits_softmax","lhg_disambiguation","fine_rru","other_postprocess")
NATIVE="native_coarse"
OTHER=STAGES[-1]


class Timeline:
    def __init__(self,cuda=None,clock=perf_counter):
        self.cuda=cuda
        self.clock=clock
        self.marks=[]
        self.active=OTHER

    def mark(self,label):
        if self.cuda is None:
            stamp=self.clock()
        else:
            stamp=self.cuda.Event(enable_timing=True)
            stamp.record(self.cuda.current_stream())
        self.marks.append((label,stamp))

    @contextmanager
    def span(self,label):
        if self.active!=OTHER:
            raise RuntimeError(f"overlapping stage {label} inside {self.active}")
        self.mark(label)
        self.active=label
        try:
            yield
        finally:
            self.mark(OTHER)
            self.active=OTHER

    def finish(self):
        self.mark(OTHER)
        if self.cuda is not None:
            self.marks[-1][1].synchronize()
        sums=dict.fromkeys(STAGES,0.)
        sums[NATIVE]=0.
        for (key,t),(_,u) in zip(self.marks,self.marks[1:]):
            ms=(u-t)*1000 if self.cuda is None else t.elapsed_time(u)
            if key==NATIVE:
                sums[NATIVE]+=ms
                key="bbr_sparse_logits_softmax"
            sums[key]+=ms
        sums["total"]=sum(sums[k] for k in STAGES)
        sums["unassigned_ms"]=sums[OTHER]
        return sums


@contextmanager
def instrument(model,timeline):
    from experiments.lowtex_pro5000_hr_aug.models import slim_wrapper as wrapper
    from src import slim
    def wrap(obj,attr,key):
        old=getattr(obj,attr)
        @wraps(old)
        def call(*args,**kwargs):
            with timeline.span(key):
                return old(*args,**kwargs)
        return patch.object(obj,attr,call)
    with ExitStack() as stack:
        if model.ccfi is None:
            # Prevent the native diagnostic stopwatch from synchronizing each stage.
            # It only fills unused timing fields on this instrumented forward.
            class Timer:
                elapsed_time=0.
                def __enter__(self):return self
                def __exit__(self,*args):return False
            stack.enter_context(patch.object(slim,"CudaTimer",Timer))
            for obj,attr,key in ((model.core.feature_backbone,"forward","backbone"),(model.core.fine_upsample,"forward","fine_rru"),
                    (model.core,"_coarse_correlation",NATIVE),(model.core,"_coarse_match_norm_clue",NATIVE),
                    (model.core,"_fine_correlation","fine_rru"),(model.core,"_get_fine_coord_test","fine_rru"),(model.core,"_refinement","fine_rru")):
                stack.enter_context(wrap(obj,attr,key))
        else:
            mapping={"Backbone":"backbone","Fine Upsample":"fine_rru","CCFI":"ccfi","BBR":"bbr_routing_dedup",
                     "Sparse Correlation":"bbr_sparse_logits_softmax","Native Coarse":NATIVE,
                     "LHG":"lhg_disambiguation","Sparse Dual-Softmax":"lhg_disambiguation" if model.graph is not None else "bbr_sparse_logits_softmax",
                     "Fine Matching":"fine_rru","RRU":"fine_rru"}
            stack.enter_context(patch.object(wrapper,"timed",lambda record,key:timeline.span(mapping[key])))
            stack.enter_context(wrap(wrapper,"select_mnn","bbr_sparse_logits_softmax"))
        yield


def distribution(x):
    return dict(median=float(np.median(x)),p95=float(np.percentile(x,95)),mean=float(np.mean(x))) if x else dict(median=None,p95=None,mean=None)


def summary(rows):
    if not rows:return {}
    total=sum(r["segments"]["total"] for r in rows)
    result={}
    for s in (*STAGES,NATIVE):
        values=[r["segments"][s] for r in rows]
        result[s]=dict(**distribution(values),share_pct=100*sum(values)/total if total else None)
    return result


def increments(a,b):
    # a - b; both the numerator and the denominator use the instrumented paired observations.
    keys=lambda rows:{(r["pair_id"],r["repeat"]):r for r in rows}
    x,y=keys(a),keys(b)
    if not x or set(x)!=set(y):
        return {k:dict(ms=None,pct=None) for k in STAGES}
    diff={s:float(np.mean([x[i]["segments"][s]-y[i]["segments"][s] for i in x])) for s in (*STAGES,"total")}
    return {k:dict(ms=diff[k],pct=100*diff[k]/diff["total"] if abs(diff["total"])>=.05 else None) for k in STAGES}


def benchmark_ids(rows,mode):
    n=100 if mode=="full" else len(rows)
    if n>len(rows):raise ValueError("benchmark cohort incomplete")
    return [rows[i] for i in np.linspace(0,len(rows)-1,n,dtype=int)]


def peak_gib(cuda):
    return None if cuda is None else cuda.max_memory_reserved()/1024**3
