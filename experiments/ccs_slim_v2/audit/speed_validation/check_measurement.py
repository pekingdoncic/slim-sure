"""Exercise the actual timing, data-order and receipt path using a temporary CPU-only trainer fixture."""
from argparse import Namespace
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
import json
import types
import torch

from study import OUT, read, write
import measure


def main(with_capacity=False):
    assert not torch.cuda.is_available()
    torch.set_num_threads(1)
    from experiments.ccs_slim_v2.tests.conftest import CPUBackbone
    stub=types.ModuleType("src.backbone");stub.build_backbone=CPUBackbone
    sys.modules["src.backbone"]=stub
    from experiments.ccs_slim_v2.tests.test_training_loop import LoopFixture,VisitFixture
    from experiments.ccs_slim_v2 import common
    from experiments.ccs_slim_v2.training import trainer

    class Guard:
        cap=44
        def check(self): pass
        def poll(self): pass
        def snapshot(self): return dict(reserved_gib=0,allocated_gib=0,peak_process_gib=0,min_free_gib=100,uuid="fixture")

    def dev(*args,**kw):
        return {k:dict(status="PASS",scene_equal=dict(lt_recall=.5)) for k in common.DEV}

    guard=Guard()
    from capacity_study import ALLOCATOR_LIMITS, OUT as CAPACITY_OUT
    temp_parent = (CAPACITY_OUT if with_capacity else OUT)/".cache/tmp"
    temp_parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=temp_parent) as home, ExitStack() as stack:
        exp=Path(home)
        formal=exp/"reports/medium/toy"
        diag=exp/"diagnostics";diag.mkdir()
        mout=exp/"outputs/medium/toy/p3_v2"
        source=mout/"R1024"
        cfg=dict(common.config("p3_v2"),workers=0,pin_memory=False)
        opt=dict(mode="smoke",data_root=str(exp),report=str(formal),weights=str(exp/"toy.ckpt"),log_every=100)
        opts=Namespace(**{**opt,"report":formal,"weights":Path(opt["weights"]),"data_root":exp})
        cache=exp/"cache";cache.mkdir()
        import numpy as np
        np.save(cache/"order_166_0.npy",np.arange(32))
        (formal/"calibration").mkdir(parents=True)
        job=dict(options=opt,cfg=cfg,model="p3_v2",start=0,end=4,total=12,formal=True,micro=4,
                 precision="bfloat16",identity="toy",side=1024,checkpointing="full",previous=None,
                 directory=str(source),report=str(formal),cache=str(cache))
        for name,val in (("CCSMatcher",LoopFixture),("TrainPool",VisitFixture),("double_dev",dev),
                         ("manifest",lambda _:dict(legal_rows=211,unique_unordered=103))):
            stack.enter_context(patch.object(trainer,name,val))
        train=trainer.train_stage
        train(opts,cfg,job,guard,device="cpu")
        ck=source/"checkpoint_last.ckpt"; original_sha=common.sha(ck)
        write(source/"job.json",job)
        write(mout/"R1216/job.json",dict(job,side=1216))
        write(formal/"run.json",dict(identity="toy",science=dict(code="toy",configs={"p3_v2":cfg},budget=[4,8]),
              stages={"p3_v2/R1024/train":dict(artifacts={"p3_v2/R1024/checkpoint_last.ckpt":original_sha})}))
        stack.enter_context(patch.multiple(measure,EXP=exp,OUT=diag,FORMAL=formal,RUN="toy",MEASURE=2,WARMUP=1))
        stack.enter_context(patch.object(common,"code_identity",lambda _:"toy"))
        stack.enter_context(patch.object(torch.cuda,"get_device_name",lambda *_:"CPU fixture"))
        stack.enter_context(patch.object(trainer,"train_stage",lambda *a,**kw:train(*a,**kw,device="cpu")))
        vals=[]
        for v in ("full","selective","deferred"):
            directory=diag/v;directory.mkdir()
            x=measure.run(Namespace(model="p3_v2",side=1216,repeat=1,variant=v),directory,guard)
            assert x["status"]=="PASS" and x["start"]==4 and x["end"]==7
            assert x["first_position"]==64 and x["last_position"]==111 and len(x["seconds"])==2
            assert min(x["seconds"])>0 and read(directory/"training_summary.json")["coverage"]["visits"]==112
            vals.append(x)
        assert len({x["pair_order_sha"] for x in vals})==1 and len({x["checkpoint_sha"] for x in vals})==1
        assert all(x["losses"]==vals[0]["losses"] for x in vals)
        if with_capacity:
            trials = {}
            for cap in (44,60):
                for micro in (4,8):
                    for mode in ("full","selective"):
                        case_guard=Guard()
                        case_guard.cap=cap
                        case_guard.reserved_limit=ALLOCATOR_LIMITS[cap]
                        directory=diag/f"g{cap}_b{micro}_{mode}";directory.mkdir()
                        x=measure.run(Namespace(model="p3_v2",side=1216,repeat=1,variant=mode),
                                      directory,case_guard,micro=micro,cache_dir=diag/"capacity_index")
                        actual=read(directory/"diagnostic_job.json")
                        logs=[json.loads(line) for line in (directory/"training.jsonl").read_text().splitlines()]
                        assert actual["micro"]==micro and actual["options"]["vram_cap_gib"]==cap
                        assert x["allocator_limit_gib"]==ALLOCATOR_LIMITS[cap] and x["process_cap_gib"]==cap
                        assert x["micro"]==micro and all(r["accumulation"]==16//micro for r in logs)
                        trials[cap,micro,mode]=x
            assert len({x["sample_order_sha"] for x in trials.values()})==1
            assert len({x["checkpoint_sha"] for x in trials.values()})==1
            for micro in (4,8):
                for mode in ("full","selective"):
                    assert trials[44,micro,mode]["losses"]==trials[60,micro,mode]["losses"]
            print("PASS: 8 CPU budget/micro/recomputation arms, same 48 ordered examples at micro 4 and 8")
        assert common.sha(ck)==original_sha
    print("PASS: CPU production-loop timing hooks, 3 isolated arms, matching 48 positions, immutable source")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--with-capacity",action="store_true")
    main(parser.parse_args().with_capacity)
