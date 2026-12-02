import csv
import json
from pathlib import Path
import numpy as np
import pytest
from experiments.ccs_slim_v2.common import BUDGET,EXP,OLD,digest,read,sha,write
from experiments.ccs_slim_v2.evaluation.conversion import paired,conversion
from experiments.ccs_slim_v2.training.evidence import expected,legacy_source,history_layout
from experiments.ccs_slim_v2.training.gates import bootstrap
from experiments.ccs_slim_v2.training.summarize_results import summarize


def ledger(flags):
    return dict(source=np.arange(5),target=np.arange(5)[::-1],threshold=np.array(.5),flags=np.uint8(flags))


def flags(pool=(),rank=(),strict=(),success=()):
    out=np.ones(5,dtype=np.uint8)
    for bit,indices in ((1,pool),(2,pool),(3,rank),(4,strict),(5,success)):
        out[list(indices)] |= 1<<bit
    return out


def grids():
    return (ledger(flags((2,4),success=(2,3))),
            ledger(flags((0,1,2,3,4),(0,1),(0,),(0,3,4))))


def test_paired_added_edge_and_already_successful_neighbor():
    a,b=grids()
    r=paired(a,b,"lt")
    assert [r[k] for k in ("den","old_halo","new_halo","added","added_rank1","added_strict",
                            "added_success","rescued","lost","net")]==[5,2,5,3,2,1,2,2,1,1]
    assert paired(a,b,"other")["den"]==0
    for key,value in (("target",np.arange(5)),("source",np.arange(5)+1),("threshold",np.array(.4)),
                      ("flags",b["flags"]^1)):
        with pytest.raises(ValueError):paired(a,dict(b,**{key:value}),"lt")


def test_scene_bootstrap_fixed_denominator_and_interval():
    a={str(i):i for i in range(8)};b={s:0 for s in a}
    ci=bootstrap(a,b,set(a))
    assert ci["point_pp"]==3.5 and ci["scene_diff_pp"]==a
    assert ci["replicates"]==2000
    inds=np.random.default_rng(66).choice(np.arange(8),(2000,8),replace=True)
    np.testing.assert_allclose([ci["lower_pp"],ci["upper_pp"]],np.percentile(inds.mean(1),[2.5,97.5]))
    assert bootstrap(a,b,set(list(a)[:-1]))=={}


def toy_dev(stage,run,name,lt,wanted,grids_for=None):
    # Synthetic scores for reporting tests. Every row is labeled with its frozen dev identity.
    for dom,domain in (("md","megadepth"),("tp","texturepoor")):
        ids=sorted(wanted[dom])
        records=[]
        for ix,(s,p) in enumerate(ids):
            item=dict(scene=s,pair_id=p)
            if ix==0 and dom=="md" and grids_for is not None:
                z=stage/"after/grids/first.npz"
                z.parent.mkdir(parents=True,exist_ok=True);np.savez(z,**grids_for)
                item["grid_file"]="grids/first.npz"
            records.append(item)
        rel=Path("after")/(domain+"_pairs.jsonl")
        (stage/rel).parent.mkdir(parents=True,exist_ok=True)
        (stage/rel).write_text("".join(json.dumps(r)+"\n" for r in records))
        macro={"auc@5":50.,"auc@10":60.,"auc@20":70.}
        if dom=="md":
            macro.update(lt_recall=lt,other_recall=.5,lt_pool_rate=lt+.4,lt_halo_recall=.97)
        pooled=dict(macro,pairs=len(ids))
        pooled["auc@10"]=55.
        if dom=="md":
            pooled["lt_counts"]=dict(den=100,in_pool=60,valid_children=20)
        metrics=dict(status="PASS",domain=domain,split="dev",side=1216,model=name,run_id=run,
                 mechanism_status="PASS" if dom=="md" else "NOT_APPLICABLE",pair_records=str(rel),
                 global_metrics=pooled,scene_equal=macro,per_scene={s:macro for s,p in ids})
        write(stage/"selected"/(domain+".json"),metrics)


def toy_model(root,run,name,lt,wanted,speed=None,grid=None):
    toy_dev(root/"R1216",run,name,lt,wanted,grid)
    for side in (1024,1216):
        write(root/f"R{side}/training_summary.json",dict(precision="bfloat16",status="PASS",step=5000 if side==1024 else 8000,
              coverage={"visits":80000 if side==1024 else 128000},config=dict(seed_model=66,seed_sampler=166,seed_augmentation=266,seed_fine=366)))
    ck=root/"R1216/checkpoint_best.ckpt"
    ck.write_bytes(("fixture-"+name).encode())
    if speed:
        directory=root/"efficiency/R1216"
        write(directory/"benchmark.json",dict(status="PASS",side=1216,run_id=run,precision="float16",batch=1,
              warmup=30,repeats=3,driver={"uuid":"same-gpu"},peak_reserved_gib=speed[1],
              timing_ms={"Total":{"median":speed[0],"p95":speed[0]+2}}))
        write(directory/"samples.json",[dict(pair_id=str(i),repeat=j) for i in range(100) for j in range(3)])
    return dict(path=str(ck),sha256=sha(ck),precision="float16")


def test_rebuild_reports_provenance_conversion_and_gate(tmp_path):
    wanted=expected(); a,b=grids()
    old=tmp_path/"imported"; oldrun="fixture-legacy"; run="fixture-v2"
    official=tmp_path/"fixture.ckpt";official.write_bytes(b"official-test")
    texture=old/"calibration/texture_R1216.json";write(texture,{"fixture":True})
    manifest_hash="fixture-manifest";solver="fixture-solver"
    freeze={"P0":{"sha256":sha(official),"precision":"float16"}}
    for m,lt,speed in (("P1",.24,(100.,5.)),("P3",.25,None),("P4",.26,None)):
        freeze[m]=toy_model(old/"outputs"/m/oldrun,oldrun,m,lt,wanted,speed)
    write(old/"model_freeze.json",dict(identity="fixture",source=legacy_source(),models=freeze,manifests=manifest_hash))
    write(old/"progress.json",dict(run_id=oldrun,identity="fixture",budgets=[5000,3000]))
    path=old/"final/ablation_results.csv";path.parent.mkdir()
    path.write_text("model,md_dev_auc10,tp_dev_auc10,run_id\nP3,55,60,"+oldrun+"\n")
    # Deliberately absurd sealed columns must never enter development results.
    (path.parent/"final_comparison.csv").write_text("model,megadepth_auc10,texturepoor_auc10\nP3,999,999\n")
    report=tmp_path/"report";output=tmp_path/"output"
    chosen={}
    for m,lt,speed in (("p3_v2",.28,None),("p4_v2",.29,(110.,2.))):
        chosen[m]=toy_model(output/m,run,m,lt,wanted,speed,grid=b if m=="p3_v2" else None)
    write(report/"selection.json",chosen)
    for k,g in ((8,a),(16,b)):
        directory=output/"historical_replay"/f"K{k}"
        (directory/"grids").mkdir(parents=True)
        np.savez(directory/"grids/first.npz",**g)
        scene,pair=sorted(wanted["md"])[0]
        (directory/"megadepth_pairs.jsonl").write_text(json.dumps(dict(scene=scene,pair_id=pair,grid_file="grids/first.npz"))+"\n")
    write(report/"run.json",dict(mode="medium",run_id=run,models=list(chosen),status="FIXTURE",output=str(output),
          science=dict(baseline_report=str(old),weights=str(official),weights_sha=sha(official),solver_sha=solver,
                       texture_sha=sha(texture),manifest_sha=manifest_hash,protocol={"fixture":"v2"},
                       configs={k:dict(refine_iters=2) for k in chosen})))
    receipt=summarize(report)
    for name in ("final_comparison.csv","final_comparison.md","FINAL_RESEARCH_REPORT.md","NEGATIVE_RESULTS.md",
                 "route_conversion.csv","gate_receipt.json","development_sources.json","differences.csv","scene_bootstrap.json"):
        assert (report/name).stat().st_size>0
    assert receipt["overall"]=="GO"
    rows={r["model"]:r for r in csv.DictReader((report/"final_comparison.csv").open())}
    assert rows["P3_v1"]["md_auc10"]=="55.0" and rows["P3_v1"]["tp_auc10"]=="60.0"
    assert rows["P3_v1"]["lt_pct"]=="25.0" and rows["P2"]["median_ms"]=="N/A"
    assert rows["P4_v2"]["infer_reserved_gib"]=="2.0" and rows["P4_v2"]["training_peak_reserved_gib"]=="N/A"
    routes=list(csv.DictReader((report/"route_conversion.csv").open()))
    pooled=[r for r in routes if r["level"]=="pooled" and r["band"]=="lt"]
    assert len(pooled)==2
    for r in pooled:
        assert [r[k] for k in ("added","rescued","lost","net","pairs","expected")]==["3","2","1","1","1","256"]
        assert float(r["scene_equal_pp"])==20.
    ci=read(report/"scene_bootstrap.json")["P4_v2 - P3_v2"]
    assert ci["point_pp"]==pytest.approx(1.) and ci["lower_pp"]==pytest.approx(1.)
    # Alter one raw pair record: published count stays 256 but gate now sees incomplete coverage.
    f=output/"p4_v2/R1216/after/megadepth_pairs.jsonl"
    f.write_text("\n".join(f.read_text().splitlines()[:-1])+"\n")
    assert summarize(report)["overall"]=="INSUFFICIENT_EVIDENCE"


def test_explicit_standalone_normalized_baseline_missing_evidence(tmp_path):
    from experiments.ccs_slim_v2.training.evidence import historical
    file=tmp_path/"external_dev.csv"
    file.write_text("model,md_dev_auc10,tp_dev_auc10,auc_scale,run_id\nP3,0.63,0.071,1,explicit-baseline\n")
    result=historical(file,expected(),"solver")["P3_v1"][0]
    assert result["run_id"]=="explicit-baseline" and result["md_auc10"]==63.
    assert result["tp_auc10"]==pytest.approx(7.1)
    assert not result["md_complete"] and result["md_pairs"]==0 and not result["checkpoint_verified"]
