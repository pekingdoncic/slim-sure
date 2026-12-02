import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pytest
import torch
from experiments.ccs_slim_v2_diag.diag import native
from experiments.ccs_slim_v2_diag.diag.context import runtime_dir
from experiments.ccs_slim_v2_diag.diag.protocol import HERE,root_path,cohort,read,write,pair_key
from experiments.ccs_slim_v2_diag.diag.profile_latency import benchmark_ids
from experiments.ccs_slim_v2_diag.diag.sweep_k_thr import top_indices
from experiments.ccs_slim_v2_diag.diag.scan_engine import truncated,stage_store
from experiments.ccs_slim_v2_diag.diag.sweep_k_thr import Config

def test_manifest_first_then_loader_and_sealed_never_opened(monkeypatch):
    md=[dict(scene=str(i),pair_id=f"{i}/0") for i in range(8)]
    tp=[dict(scene=s,pair_id=f"{s}/{i}",image0=f"{s}/bag/images/0.png",image1=f"{s}/bag/images/1.png") for s in ("1012","1026","1029") for i in range(100)]
    c={"md":cohort(md,"md","smoke"),"tp":cohort(tp,"tp","smoke")}
    ctx=SimpleNamespace(allowed={k:set(map(pair_key,v)) for k,v in c.items()})
    visited=[]
    def load(ctx,dom,split,r,side,point_gt):
        assert split=="dev" and side==1216
        visited.append(pair_key(r));return {},{}
    with patch("experiments.lowtex_pro5000_hr_aug.evaluation.datasets.load_record",load):
        for domain,records in c.items():
            for r in records:native.load_pair(ctx,domain,r)
        with pytest.raises(ValueError):native.load_pair(ctx,"tp",dict(tp[0],scene="1000"))
        with pytest.raises(ValueError):native.load_pair(ctx,"test",tp[0])
        with pytest.raises(ValueError):native.load_pair(ctx,"tp",tp[2])
    assert len(visited)==len(set(visited))==8
    assert read(HERE/"configs/protocol.json")["sealed"]=={"Texture-Poor 14 test":"NOT_RUN","MegaDepth-1500":"NOT_RUN","ScanNet-1500":"NOT_RUN"}
    assert benchmark_ids(list(range(256)),"full")==np.linspace(0,255,100,dtype=int).tolist()

def test_help_interpreter_does_not_import_cuda():
    result=subprocess.run([os.sys.executable,"-B","-c",
        "import sys; from experiments.ccs_slim_v2_diag.diag.run import arguments;"
        "\ntry: arguments(['--help'])\nexcept SystemExit: pass\nassert 'torch' not in sys.modules"],capture_output=True,text=True,check=True)
    assert "--jamma-weights" in result.stdout and "--texturepoor-root" in result.stdout

def test_storage_scope_and_mode_resume(tmp_path,monkeypatch):
    import experiments.ccs_slim_v2_diag.diag.context as mod
    monkeypatch.setattr(mod,"HERE",tmp_path)
    ctx=SimpleNamespace(identity="one",mode="smoke",details={},data={},code={},protocol={},cohorts={})
    a=runtime_dir(ctx,False);assert runtime_dir(ctx,True)==a
    ctx.mode="full";b=runtime_dir(ctx,True);assert b!=a
    ctx.identity="two";assert runtime_dir(ctx,True)!=b
    assert root_path(HERE).is_dir()

def test_fine_confidence_matches_native_and_empty():
    torch.manual_seed(3)
    d=dict(m_idx_it=torch.tensor([0,0,1]),i_idx_it=torch.tensor([1,0,1]),j_idx_it=torch.tensor([1,0,0]),sim_matrix_f=torch.randn(2,2,2))
    s=native.confidence(d,np.arange(3))
    scores=d["sim_matrix_f"].softmax(1)*d["sim_matrix_f"].softmax(2)
    expected=scores[d["m_idx_it"],d["i_idx_it"],d["j_idx_it"]].numpy()
    assert np.allclose(s,expected) and not len(native.confidence(d,np.array([],int)))

def test_top_replay_fallback(tmp_path,monkeypatch):
    rows=[dict(scene="s",pair_id=str(i)) for i in range(3)]
    ctx=SimpleNamespace(out=tmp_path,identity="test",cohorts={"md":rows,"tp":[]})
    base=Config(8,.1);small=Config(8,.1,1)
    parent=stage_store(ctx,"p4_v2",base);fake=np.array([[0.,0.],[1.,0.]])
    for r in rows:
        meta=dict(scene="s",pair_id=r["pair_id"],wh=[[4,4],[4,4]],K0=np.eye(3).tolist(),K1=np.eye(3).tolist(),T_0to1=np.eye(4).tolist())
        parent.save("md",r,dict(scene_id="s",pair_id=r["pair_id"],n_matches=2,pose_error=None),meta,dict(p=fake,q=fake,score=np.array([.9,.1])))
    def load(c,d,r):
        return {},native.restore_meta(parent.get(d,r)["meta"])
    with patch.object(native,"load_pair",load),patch.object(native,"forward",return_value={}),patch.object(native,"extract",return_value=dict(p=fake,q=fake,score=np.array([.01,.99]))):
        truncated(ctx,None,base,[small])
    assert all(stage_store(ctx,"p4_v2",small).get("md",r)["row"]["fallback"] for r in rows)
