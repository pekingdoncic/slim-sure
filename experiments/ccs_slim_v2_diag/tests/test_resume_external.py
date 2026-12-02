import json,os,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from experiments.ccs_slim_v2_diag.diag.protocol import read,digest,write,receipt,pair_key
from experiments.ccs_slim_v2_diag.diag.store import PairStore
from experiments.ccs_slim_v2_diag.diag.eval_external_baselines import evaluate,MODELS,check_output
from experiments.ccs_slim_v2_diag.diag.report import render
from experiments.ccs_slim_v2_diag.diag.run import arguments
from experiments.ccs_slim_v2_diag.diag.metrics import aggregate
from experiments.ccs_slim_v2_diag.diag.context import runtime_dir
from experiments.ccs_slim_v2_diag.diag.scan_engine import stage_store

def test_receipt_hashes_inputs_artifact_and_scope(tmp_path,monkeypatch):
    r=dict(scene="s",pair_id="p")
    rec=dict(scene_id="s",pair_id="p")
    def store(mode,solver,thr,ck):
        return PairStore(tmp_path,digest([mode,solver,thr,ck]))
    s=store("full","solver",.1,"ck")
    s.save("md",r,rec,arrays={"x":np.arange(3)})
    assert s.get("md",r)["row"]==rec
    for opts in [("smoke","solver",.1,"ck"),("full","new",.1,"ck"),("full","solver",.2,"ck"),("full","solver",.1,"other")]:
        assert store(*opts).get("md",r) is None
    s.path("md",r).with_suffix(".npz").write_bytes(b"invalid")
    assert s.get("md",r) is None
    s.save("md",r,rec,arrays={"x":np.arange(3)})
    assert np.array_equal(s.arrays("md",r)["x"],[0,1,2])
    monkeypatch.setenv("DIAG_V2_RUN_DIR","old")
    monkeypatch.setenv("JAMMA_DIR","env")
    assert arguments(["--jamma-dir","cli","--mode","full"]).jamma_dir=="cli"
    assert arguments([]).v2_run_dir=="old"

def test_external_statuses_rebuild_and_no_gpu(tmp_path,monkeypatch):
    import experiments.ccs_slim_v2_diag.diag.eval_external_baselines as ext
    ctx=SimpleNamespace(out=tmp_path/"reports/smoke/one",identity="s",texturepoor_root=tmp_path,
                        cohorts={"tp":[]},external={})
    ctx.out.mkdir(parents=True)
    for i,sc in enumerate(("1012","1026","1029")):
        row=dict(scene=sc,pair_id=str(i),image0=f"{sc}/bag/images/0.png",image1=f"{sc}/bag/images/1.png",
                 wh0=[64,64],wh1=[64,64],K0=np.eye(3).tolist(),K1=np.eye(3).tolist(),T_0to1=np.eye(4).tolist())
        ctx.cohorts["tp"].append(row)
    for key in MODELS:ctx.external[key]=dict(reason=None,python=sys.executable,adapter="mock")
    def stub(cmd,**kw):
        req=read(cmd[-1]);job=req["key"];out=Path(req["output"])
        if job=="jamma":
            write(out.parent/"worker_status.json",dict(reason="missing dependency"));return SimpleNamespace(returncode=78)
        for i,r in enumerate(req["rows"]):
            if job=="sure" and i==1:
                write(out.parent/"worker_status.json",dict(reason="adapter failed"));return SimpleNamespace(returncode=1)
            data=dict(scene=r["scene"],pair_id=r["pair_id"],space="original_pixel",p=[],q=[],preprocess={},latency_ms=None,peak_gib=None)
            receipt(out/(r["file"]+".json"),req["identity"],data)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(ext.subprocess,"run",stub)
    results=[evaluate(ctx,k) for k in MODELS]
    assert [r["status"] for r in results]==["SKIPPED","ERROR","OK"]
    assert results[1]["completed"]==1 and results[-1]["failures"]==3 and results[-1]["tp_auc10"]==0
    assert results[-1]["infer_reserved_gib"] is None
    store=PairStore(ctx.out/"external/loma/pairs",digest([ctx.identity,"loma",ctx.external["loma"],list(map(pair_key,ctx.cohorts["tp"]))]))
    raw=[store.get("tp",r)["row"] for r in ctx.cohorts["tp"]]
    assert aggregate(raw,list(map(pair_key,ctx.cohorts["tp"])),"tp")[0]["tp_auc10"]==results[-1]["tp_auc10"]
    write(ctx.out/"status.json",dict(status="PARTIAL",mode="smoke",errors={}))
    write(ctx.out/"results.json",dict(external_baselines=results))
    render(ctx.out)
    assert len([x for x in (ctx.out/"DIAGNOSIS_REPORT.md").read_text().splitlines() if x.startswith("## ")])==4
    assert all((ctx.out/(n+".csv")).exists() for n in ("sweep_k_thr","latency_profile","fp_audit","dustbin_pose_oracle","external_baselines"))
    with pytest.raises(ValueError):check_output(dict(scene="s",pair_id="p",space="network",p=[],q=[]),("s","p"))
