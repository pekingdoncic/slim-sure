"""Exercise the actual trainer state machine on CPU; all data and scores here are fixtures."""
from argparse import Namespace
from pathlib import Path
import pytest
import torch
from torch import nn
from experiments.ccs_slim_v2.common import config,read


class LoopFixture(nn.Module):
    def __init__(self,cfg,weights):
        super().__init__()
        self.cfg=cfg
        self.core=nn.Module()
        self.core.feature_backbone=nn.Linear(1,2)
        self.head=nn.Linear(2,1)

    def training_loss(self,d,injection):
        feature=self.core.feature_backbone(d["x"])
        loss=(self.head(feature)-(1+injection)).square().mean()
        return loss,[dict(valid_geometry=1,route_loss=float(loss.detach())) for _ in d["position"]]


class VisitFixture(torch.utils.data.Dataset):
    def __init__(self,base,cache,side,cfg,start,stop):
        self.start=start
        self.stop=stop
    def __len__(self):
        return self.stop-self.start
    def __getitem__(self,index):
        p=self.start+index
        return dict(position=p,pair_id=p%103,row_id=p%211,x=torch.tensor([(p%11)/11]))


class MemoryFixture:
    cap=44.
    def check(self): pass
    def snapshot(self):return dict(reserved_gib=0.,allocated_gib=0.,peak_process_gib=0.)


def test_training_loop_recovers_last_then_switches_resolution(network,tmp_path,monkeypatch):
    # The network fixture makes native imports CPU-compatible. Only this orchestration
    # test uses the fast scalar regression model, so it can exercise all 20 updates.
    from experiments.ccs_slim_v2.training import trainer
    monkeypatch.setattr(trainer,"CCSMatcher",LoopFixture)
    monkeypatch.setattr(trainer,"TrainPool",VisitFixture)
    monkeypatch.setattr(trainer,"manifest",lambda _:dict(unique_unordered=103,legal_rows=211))
    events=[]
    def dev(model,args,side,directory,*unused,**kwargs):
        events.append((side,directory.name))
        return {domain:dict(status="PASS",scene_equal={"lt_recall":.5}) for domain in ("megadepth","texturepoor")}
    monkeypatch.setattr(trainer,"double_dev",dev)
    guard=MemoryFixture()
    cfg=config("p3_v2");cfg.update(workers=0,pin_memory=False,validation_interval=5)
    a=Namespace(weights=tmp_path/"fixture",mode="smoke",log_every=10,data_root=tmp_path)
    def job(name,side,start,end,previous=None,micro=4):
        return dict(start=start,end=end,total=20,micro=micro,precision="bfloat16",identity="fixture",
                    directory=str(tmp_path/name),report=str(tmp_path/"report"),side=side,
                    cache=str(tmp_path/"cache"),model="p3_v2",formal=True,checkpointing="off",
                    previous=str(previous) if previous else None)
    orig=trainer.save_checkpoint
    first=job("R1024",1024,0,10)
    def interrupt(path,state):
        if path.name=="checkpoint_last.ckpt" and state["step"]==4:
            raise RuntimeError("simulated crash before atomic commit")
        orig(path,state)
    monkeypatch.setattr(trainer,"save_checkpoint",interrupt)
    with pytest.raises(RuntimeError,match="simulated crash"):
        trainer.train_stage(a,cfg,first,guard,device="cpu")
    last=tmp_path/"R1024/checkpoint_last.ckpt"
    state=torch.load(last,weights_only=False)
    assert (state["step"],state["cursor"])==(3,48)
    monkeypatch.setattr(trainer,"save_checkpoint",orig)
    trainer.train_stage(a,cfg,dict(first,micro=2),guard,device="cpu")
    fixed=torch.load(last,weights_only=False)
    assert (fixed["step"],fixed["cursor"],fixed["scheduler"]["last_epoch"])==(10,160,10)
    selected=torch.load(tmp_path/"R1024/checkpoint_best.ckpt",weights_only=False)
    assert selected["step"]==5
    second=job("R1216",1216,10,20,last)
    res=trainer.train_stage(a,cfg,second,guard,device="cpu")
    assert res["coverage"]["visits"]==320 and res["coverage"]["visited_rows"]==211 and res["coverage"]["unique_pairs"]==103
    assert res["backbone_steps"]==17 and res["backbone_gradient_observed"]
    assert (1024,"after") in events and (1216,"after") in events
    import json
    recorded=[json.loads(s)["step"] for name in ("R1024","R1216")
              for s in (tmp_path/name/"training.jsonl").read_text().splitlines()]
    assert recorded==list(range(1,21))
    assert (tmp_path/"R1024/replayed_updates.jsonl").is_file()
    final=torch.load(tmp_path/"R1216/checkpoint_last.ckpt",weights_only=False)
    assert final["step"]==20 and final["scheduler"]["last_epoch"]==20 and final["cursor"]==320
