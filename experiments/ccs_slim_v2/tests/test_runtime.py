import os
import random
import subprocess
from argparse import Namespace
from pathlib import Path
import numpy as np
import pytest
import torch

from experiments.ccs_slim_v2.common import EXP,artifact_receipt,intact,read,write
from experiments.ccs_slim_v2.training.checkpoints import save_checkpoint,rng_state,restore_update
from experiments.ccs_slim_v2.training.pipeline import resolve_id,validate_resume,Pipeline,scientific
from experiments.ccs_slim_v2.training.vram_probe import envelope,fits,ranked
from experiments.ccs_slim_v2.training.options import options
from experiments.ccs_slim_v2.training.sealed import permission
from experiments.ccs_slim_v2.training.gates import evaluate,bootstrap,MISSING,NO,GO


@pytest.mark.parametrize("cap,free,own,reserved,valid",[
 (44,10,43.5,40,True),(44,9.99,15,14,False),(44,60,44.01,20,False),
 (44,20,43,40.01,False),(30,15,30,28,True),(30,12,31,27,False)])
def test_shared_device_constraints(cap,free,own,reserved,valid):
    assert fits(cap,free,own,reserved)==valid


def test_own_usage_returned_once_and_profile_tie():
    assert envelope(44,20,23,20)==30
    assert envelope(44,100,0,0)==40
    rows=[dict(micro=m,pairs_per_s=s,status="PASS") for m,s in [(2,1.),(4,2.),(8,1.99)]]
    assert [v["micro"] for v in ranked(rows+[dict(status="RESOURCE_PRESSURE",micro=16)])]==[8,4,2]


def test_lock_isolation_fingerprint_and_receipt(tmp_path):
    a=Namespace(mode="medium",resume_pipeline=True,run_id=None)
    for mode,name,sig in (("short","recent","A"),("medium","match","A"),("medium","wrong","B")):
        write(tmp_path/mode/name/"run.json",dict(mode=mode,run_id=name,identity=sig))
    assert resolve_id(a,"A",tmp_path)=="match"
    with pytest.raises(ValueError): resolve_id(a,"none",tmp_path)
    a.run_id="explicit"
    assert resolve_id(a,"A",tmp_path)=="explicit"
    with pytest.raises(ValueError):validate_resume({"identity":"A"},"B",True)
    with pytest.raises(FileExistsError):validate_resume({"identity":"A"},"A",False)
    validate_resume({"identity":"A"},"A",True)
    from experiments.ccs_slim_v2.common import lock
    with lock(tmp_path/"run.lock"):
        with pytest.raises(BlockingIOError),lock(tmp_path/"run.lock",blocking=False):
            pass
    pipe=Pipeline.__new__(Pipeline)
    pipe.identity="A"; pipe.output=tmp_path
    pipe.state={"stages":{},"timings":{}}
    pipe.persist=lambda:None
    artifact=tmp_path/"selected.ckpt"; calls=[]
    def work():
        calls.append(1); artifact.write_text("verified result")
        return [artifact]
    pipe.stage("m/R/train",{"a":1},work)
    pipe.stage("m/R/train",{"a":1},work)
    assert len(calls)==1
    artifact.write_text("truncated")
    pipe.stage("m/R/train",{"a":1},work)
    artifact.unlink()
    pipe.stage("m/R/train",{"a":1},work)
    assert len(calls)==3
    rec=artifact_receipt(tmp_path,[artifact],"A")
    assert not intact(tmp_path,rec,"B")


def test_resume_optimizer_scheduler_precision_rng_cursor(tmp_path):
    def fresh():
        model=torch.nn.Linear(2,1)
        opt=torch.optim.AdamW(model.parameters(),lr=.002)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,4)
        return model,opt,sched,torch.amp.GradScaler("cpu",init_scale=16)
    random.seed(66);np.random.seed(166);torch.manual_seed(266)
    model,opt,sched,scaler=fresh()
    def update(model,opt,sched,scaler,position):
        x=torch.randn(16,2)+float(np.random.rand())+random.random()+position/16
        opt.zero_grad()
        scaler.scale(model(x).square().mean()).backward()
        scaler.step(opt);scaler.update();sched.step()
    update(model,opt,sched,scaler,0)
    checkpoint=tmp_path/"last.ckpt"
    save_checkpoint(checkpoint,dict(identity="same",config_hash="config",precision="fp32",
            model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),
            rng=rng_state(),step=1,cursor=16))
    committed=torch.load(checkpoint,weights_only=False)
    update(model,opt,sched,scaler,16)
    reference=[p.detach().clone() for p in model.parameters()]
    # Simulate failure in an uncommitted batch, including consumed RNG and changed parameters.
    update(model,opt,sched,scaler,32)
    assert torch.load(checkpoint,weights_only=False)["cursor"]==16
    model,opt,sched,scaler=fresh()
    restore_update(committed,model,opt,sched,scaler,"same","config","fp32",4)
    update(model,opt,sched,scaler,committed["cursor"])
    for a,b in zip(reference,model.parameters()): torch.testing.assert_close(a,b,rtol=0,atol=0)
    assert sched.last_epoch==2 and scaler.state_dict()["_growth_tracker"]==2
    with pytest.raises(ValueError,match="cursor"):
        restore_update(dict(committed,cursor=17),model,opt,sched,scaler,"same","config","fp32",4)


def sample(**kwargs):
    r=dict(budget=128000,resolution=1216,eval_precision="float16",seeds="66/166/266/366",initial_sha="w",
           budget_verified=True,checkpoint_verified=True,train_precision="bfloat16/bfloat16",manifest_sha="m",solver_sha="s",
           texture_sha="t",md_cohort="m256",tp_cohort="t300",md_complete=True,tp_complete=True,
           md_aggregation="scene_equal",tp_aggregation="scene_equal",speed_complete=True,speed_protocol="B1",
           cohort_sha="100x3",gpu_uuid="gpu",lt_pct=20.,other_pct=40.,md_auc10=70.,tp_auc10=5.,
           pool_pct=80.,halo_pct=95.,median_ms=100.,infer_reserved_gib=5.)
    return dict(r,**kwargs)


def passing():
    return {"P1":sample(),"P3_v1":sample(),
            "P3_v2":sample(lt_pct=22.27,pool_pct=80.01,other_pct=39.5,md_auc10=69.5,tp_auc10=4.5),
            "P4_v2":sample(lt_pct=23.,other_pct=39.,md_auc10=69.,tp_auc10=4.,median_ms=110.,infer_reserved_gib=2.)}


def test_gates_inclusive_and_strict_evidence_precedence():
    rows=passing()
    g=evaluate(rows,{"lower_pp":.0001})
    assert g["overall"]==GO and g["p3"]["status"]==GO
    assert evaluate(rows,{"lower_pp":0.})["p4"]["status"]==NO
    rows["P3_v2"]["pool_pct"]=80.
    assert evaluate(rows,{})["overall"]==NO
    rows=passing();rows["P4_v2"]["speed_complete"]=False; rows["P4_v2"]["median_ms"]=999
    assert evaluate(rows,{"lower_pp":1})["overall"]==MISSING
    rows["P4_v2"]["other_pct"]=38.99
    assert evaluate(rows,{})["overall"]==NO


@pytest.mark.parametrize("section,field,value,group",[
 ("P3_v2","lt_pct",22.269,"p3"),("P3_v2","other_pct",39.499,"p3"),
 ("P3_v2","md_auc10",69.499,"p3"),("P3_v2","tp_auc10",4.499,"p3"),
 ("P4_v2","md_auc10",68.999,"p4"),("P4_v2","tp_auc10",3.999,"p4"),
 ("P4_v2","median_ms",110.001,"resources"),("P4_v2","infer_reserved_gib",2.001,"resources")])
def test_gate_individual_failure(section,field,value,group):
    rows=passing();rows[section][field]=value
    assert evaluate(rows,{"lower_pp":.1})[group]["status"]==NO


@pytest.mark.parametrize("mode,flag,gate,full,freeze,budget",[
 ("smoke",True,GO,True,True,True),("short",True,GO,True,True,True),
 ("medium",False,GO,True,True,True),("medium",True,NO,True,True,True),
 ("medium",True,GO,False,True,True),("medium",True,GO,True,False,True),
 ("full",True,GO,True,True,False)])
def test_forbidden_sealed_loader_never_called(tmp_path,monkeypatch,mode,flag,gate,full,freeze,budget):
    from experiments.ccs_slim_v2.evaluation import dev
    write(tmp_path/"run.json",dict(science={}))
    write(tmp_path/"gate_receipt.json",dict(overall=gate))
    if freeze:write(tmp_path/"sealed_freeze.json",dict(full_dev=full,same_budget=budget))
    a=Namespace(mode=mode,eval_sealed_test=flag,report=tmp_path)
    assert permission(mode,flag,gate,full,freeze,budget)
    called=[]
    monkeypatch.setattr(dev,"records",lambda *unused:called.append(True))
    model=torch.nn.Linear(1,1)
    with pytest.raises(PermissionError):
        dev.evaluate(model,a,1216,"megadepth","test",tmp_path,tmp_path,"float16",None)
    assert called==[]


def test_cli_precedence_and_dry_run_isolation(tmp_path,monkeypatch):
    monkeypatch.setenv("SLIM_WEIGHTS","env.ckpt")
    a=options(["--repo-root",str(tmp_path),"--weights","cli.ckpt","--models","all"])
    assert a.weights==tmp_path/"cli.ckpt" and a.models[0]=="p0"
    root=EXP.parents[1]
    def before():
        return {str(f):f.stat().st_mtime_ns for f in (EXP/"reports").rglob("*") if f.is_file()}
    saved=before()
    for argv in (["--help"],["--dry-run","--models","p3_route_ctrl,p3_v2","--mode","short"]):
        out=subprocess.run(["bash",str(EXP/"scripts/run_v2_pipeline.sh"),*argv,"--python",os.sys.executable],
                           cwd=root,capture_output=True,text=True)
        assert out.returncode==0,out.stderr
    assert before()==saved


def test_protocol_hash_and_machine_paths():
    from experiments.ccs_slim_v2.common import verify_protocol
    assert len(verify_protocol())==2
    import re
    pat=re.compile(r"(?:/home/[A-Za-z0-9_.-]+/|[A-Za-z]:[\\/](?:Users|projects)[\\/])")
    for folder in (EXP,EXP/"models",EXP/"training",EXP/"evaluation",EXP/"scripts",EXP/"tests"):
        for p in folder.iterdir():
            if p.suffix in (".py",".sh",".yaml"):
                assert not pat.search(p.read_text()),p
