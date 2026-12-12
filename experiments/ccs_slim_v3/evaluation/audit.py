"""Observe existing Python call sites and ATen operations in a separate diagnostic pass."""
import sys
from contextlib import contextmanager,ExitStack
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from experiments.lowtex_pro5000_hr_aug.models import slim_wrapper as wrapper, sparse_dual_softmax as ds, hypothesis_graph as graph


class OperationTrace(TorchDispatchMode):
    def __init__(self,audit):
        super().__init__()
        self.audit=audit

    def __torch_dispatch__(self,func,types,args=(),kwargs=None):
        key={torch.ops.aten._softmax.default:"local_topm_softmax",torch.ops.aten.index_add.default:"residual_writeback"}.get(func)
        if key is None or not self.audit.in_graph:
            return func(*args,**(kwargs or {}))
        with self.audit.span(key,args[0].numel()):
            return func(*args,**(kwargs or {}))


class Audit:
    def __init__(self):
        self.events=[]
        self.phase="forward"
        self.in_graph=False

    @contextmanager
    def span(self,key,size=None):
        start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        try:yield
        finally:
            end.record()
            self.events.append((self.phase,key,size,start,end))

    @contextmanager
    def instrument(self,model):
        oldds=wrapper.dual_logp
        oldlse=ds.segment_lse
        oldgraph=model.graph.forward
        oldtop=graph.top_table
        lse=0
        def dual(x,keys,*args):
            nonlocal lse
            lse=0
            with self.span("full_dual_softmax",len(keys)):return oldds(x,keys,*args)
        def segments(x,*args):
            nonlocal lse
            lse+=1
            with self.span("row_lse" if lse==1 else "col_lse",len(x)):return oldlse(x,*args)
        def top(x,*args):
            with self.span("topm_selection",len(x)):return oldtop(x,*args)
        def run_graph(*args,**kwargs):
            self.in_graph=True
            try:
                with self.span("lhg_whole",args[2].numel()):return oldgraph(*args,**kwargs)
            finally:self.in_graph=False
        previous=sys.getprofile()
        frames={}
        def observe(frame,event,arg):
            if frame.f_code.co_name=="message" and frame.f_globals.get("__name__")==graph.__name__:
                if event=="call":
                    span=self.span("graph_aggregation",len(frame.f_locals["start_ids"]))
                    span.__enter__();frames[id(frame)]=span
                elif event=="return" and id(frame) in frames:
                    frames.pop(id(frame)).__exit__(None,None,None)
        with ExitStack() as stack:
            for obj,name,fn in ((wrapper,"dual_logp",dual),(ds,"segment_lse",segments),(graph,"top_table",top),(model.graph,"forward",run_graph)):
                stack.enter_context(patch.object(obj,name,fn))
            stack.enter_context(OperationTrace(self))
            sys.setprofile(observe)
            try:yield
            finally:sys.setprofile(previous)

    def records(self):
        torch.cuda.synchronize()
        return [dict(phase=p,operation=k,elements=n,ms=a.elapsed_time(b)) for p,k,n,a,b in self.events]
