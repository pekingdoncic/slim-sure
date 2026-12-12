from collections import Counter
import base64
import gzip
import json
from pathlib import Path
import time

import numpy as np
import pytest
from archive import BASE,check,compact,fingerprint,make_plan
import science as sc
from probe import BudgetExpired,limited,run_path
from summaries import summarize
from verify import independent_auc,verify
from reporting import csvfile


def fixture(n=160):
    rng=np.random.default_rng(120)
    k=np.array([[750.,0,320],[0,670.,240],[0,0,1.]])
    rot=np.array([[np.cos(.12),0,np.sin(.12)],[0,1,0],[-np.sin(.12),0,np.cos(.12)]])
    t=np.array([.5,.07,.03]);T=np.eye(4);T[:3,:3]=rot;T[:3,3]=t
    pts=rng.uniform([-1,-1,4],[1,1,8],(n,3))
    def project(x):
        h=x@k.T
        return h[:,:2]/h[:,2:3]
    p=project(pts);q=project(pts@rot.T+t)
    arr=dict(p=p,q=q,score=np.resize(np.array([.5,.3,.5,.9],np.float32),n),native_index=np.arange(n,dtype=np.int64),original_domain_valid=np.ones(n,bool))
    data=dict(dataset="tp",scene="1029",pair_id="test",direction="0to1",model="P4_K8",manifest_ordinal=0,uid="u",
        meta=dict(K0=k.tolist(),K1=k.tolist(),T_0to1=T.tolist(),wh=[[640,480],[640,480]]),archive_status="ok",archive_r=0.,archive_t=0.,
        frames=["a","b"],archive_blob="blob",archive_receipt="receipt",live_id_status="verified",score_source="test")
    data["input_sha"]=sc.ordered_sha(p,q,arr["score"],arr["native_index"])
    return data,arr


def test_orders_members_and_native_ties():
    d,a=fixture()
    a["p"][1]=a["p"][0]
    for spec in sc.methods("quick"):
        ix,_,_=sc.rank_inputs(spec,d,a)
        assert sorted(ix)==list(a["native_index"])
        zipped=list(zip(a["p"][ix,0],a["q"][ix,1],a["score"][ix]))
        assert zipped==[(a["p"][i,0],a["q"][i,1],a["score"][i]) for i in ix]
    ix=sc.rank_inputs(sc.methods("quick")[2],d,a)[0]
    assert ix.tolist()==sorted(range(len(ix)),key=lambda i:(-a["score"][i],i))


def test_permutation_identity():
    d,a=fixture();b=sc.methods("quick")[1]
    draw=lambda spec,item:sc.rank_inputs(spec,item,a)[0]
    assert np.array_equal(draw(b,d),draw(b,d))
    for key in ("pair_id","direction"):
        assert not np.array_equal(draw(b,d),draw(b,dict(d,**{key:"changed"})))
    assert not np.array_equal(draw(b,d),draw(sc.Method("B1",b.solver,b.ordering,1),d))


def test_sampson_original_direction_and_invalid():
    d,a=fixture();m=d["meta"]
    e,v,g=sc.sampson(m,a["p"],a["q"]);assert np.max(e)<1e-18 and v.all() and g.all()
    reversed_error=sc.sampson(m,a["q"],a["p"])[0]
    assert reversed_error.max()>1
    bad=dict(m,T_0to1=np.eye(4).tolist())
    e,v,g=sc.sampson(bad,a["p"],a["q"]);assert np.isinf(e).all() and not v.any() and not g.any()


@pytest.mark.parametrize("name",["RANSAC","USAC_PROSAC","USAC_MAGSAC"])
def test_actual_opencv_solver(name):
    d,a=fixture()
    spec=sc.Method("X",name,"native")
    r,m=sc.solve_ordered(spec,d["meta"],a["p"],a["q"])
    assert r["solver_method"]==getattr(sc.cv,name) and r["status"]=="ok" and r["inliers"]>0
    assert r["normalized_solver_sha"]==sc.ordered_sha(*sc.normalized(d["meta"],a["p"],a["q"]))
    second,sm=sc.solve_ordered(spec,d["meta"],a["p"],a["q"])
    assert r==second and m==sm and sc.unpacked(m["estimate_mask"]).size==len(a["p"])


@pytest.mark.parametrize("n",[0,4])
def test_short_inputs_and_failure_denominator(n):
    d,a=fixture(n)
    for spec in sc.methods("quick"):
        r,m=sc.solve_ordered(spec,d["meta"],a["p"],a["q"])
        assert r["status"]=="insufficient_matches" and r["rotation_deg"] is None and m["recover_mask"] is None
    assert sc.native_auc([1,None])["auc@10"]==pytest.approx(sc.native_auc([1])["auc@10"]/2)
    assert independent_auc([1,None,10])==pytest.approx(sc.native_auc([1,None,10]))


def test_budget_isolation_and_registered_plan():
    with pytest.raises(BudgetExpired): limited(lambda:time.sleep(.15),time.monotonic()+.015)
    with pytest.raises(BudgetExpired): limited(lambda:1,time.monotonic()-.1)
    assert run_path(BASE/"reports","quick","test")!=run_path(BASE/"reports","full","test")
    with pytest.raises(ValueError):run_path(BASE/"../","full","test")
    cohorts={d:[dict(scene=s,pair_id=f"{s}/{i}") for s in ss for i in range(count)] for d,ss,count in [("tp",["1012","1026","1029"],100),("md",["0008"],32)]}
    a,b=make_plan(cohorts,"quick"),make_plan(cohorts,"full")
    assert len(a)==32 and len(b)==332 and [x["scene"] for x in a[:4]]==["1012","1026","1029","0008"]
    assert [int(x["pair_id"].split("/")[1]) for x in a if x["scene"]=="1029"]==list(range(0,100,11))


def test_full_noise_and_truncation():
    d,a=fixture(); rng=np.random.default_rng(34);a["q"]+=rng.normal(0,3,a["q"].shape)
    ss=sc.methods("full"); expected=None
    for spec in ss:
        ix,info,more=sc.rank_inputs(spec,d,a)
        if spec.name=="C": expected=ix
        if spec.name in ("C_75","C_50"):assert np.array_equal(ix,expected[:len(ix)])
        if spec.ordering=="noisy_oracle_rho07":
            assert abs(info["rho"]-.70)<.02
            assert np.array_equal(ix,np.argsort(sc.unpacked(more["predicted_error"]),kind="stable"))
    assert len([x for x in ss if x.ordering=="random"])==5
    pred,info=sc.noisy(np.array([1.,1.,np.inf]),123)
    assert info["rho"] is None and info["rho_reason"] and len(pred)==3


def test_offline_raw_input_and_auc_readback(tmp_path,monkeypatch):
    import verify as module
    d,a=fixture()
    original={k:v.copy() for k,v in a.items()}
    r,_=sc.solve_ordered(sc.methods("quick")[0],d["meta"],a["p"],a["q"])
    d.update(archive_r=r["rotation_deg"],archive_t=r["translation_deg"])
    methods=[sc.measurement(s,d,a) for s in sc.methods("quick")]
    e,v,g=sc.sampson(d["meta"],a["p"],a["q"]);a.update(sampson_px2=e,sampson_valid=v,epi_pass=g)
    block=dict(data=d,raw={k:sc.packed(x) for k,x in a.items()},methods=methods)
    rows=[m["row"] for m in methods];item={k:d[k] for k in ["dataset","model","scene","direction","pair_id","manifest_ordinal"]}
    proto=dict(weights={"P4_K8":{}},plan=[item],methods=[sc.asdict(x) for x in sc.methods("quick")],mode="quick",fixed_93=["test"],auc_atol=sc.AUC_TOL)
    cfg=dict(protocol=proto,items=[dict(item,block="p00000")],statistics=summarize(proto,rows))
    monkeypatch.setattr(module,"load_pair",lambda *args:(d,original))
    csvfile(tmp_path/"pair_results.csv",rows,["method"])
    def publish():
        out=tmp_path/"report.html"
        raw=base64.b64encode(gzip.compress(compact(block).encode())).decode()
        out.write_text('<script id="experiment" type="application/json">'+compact(cfg)+'</script>\n<script id="p00000" type="application/octet-stream">'+raw+'</script>\n')
        return out
    assert verify(publish(),tmp_path,{"tp":[{}]},rows)["method_rows"]==4
    from standalone import verify_html_alone
    assert verify_html_alone(publish())["max_auc_difference"]<=sc.AUC_TOL
    block["methods"][1]["indices"]=block["methods"][0]["indices"]
    with pytest.raises(ValueError):verify(publish(),tmp_path,{"tp":[{}]},rows)


def test_prefilter_indices_require_an_exact_archive_hash():
    from archive import prefilter_gap
    original=np.array([0,1,4,5,6],dtype=np.int64)
    assert prefilter_gap(len(original),fingerprint(original))==(2,2)
    assert prefilter_gap(5,"0"*64) is None


def test_expiry_inside_a_pair_commits_only_observed_rows(tmp_path,monkeypatch):
    from argparse import Namespace
    import probe
    import reporting
    d,a=fixture()
    r,_=sc.solve_ordered(sc.methods("quick")[0],d["meta"],a["p"],a["q"])
    d.update(archive_r=r["rotation_deg"],archive_t=r["translation_deg"],archive_epi=len(a["p"]),archive_epi_den=len(a["p"]))
    plan=[{"dataset":"tp","scene":"1029","pair_id":"test","direction":"0to1","manifest_ordinal":0},
          {"dataset":"tp","scene":"1012","pair_id":"other","direction":"0to1","manifest_ordinal":1}]
    original_dump=probe.dump_block
    monkeypatch.setattr(probe,"dump_block",lambda path,obj:original_dump(path,obj) if path.is_relative_to(tmp_path) else None)
    monkeypatch.setattr(probe,"registry",lambda c:({"manifest":{},"solver_protocol":{},"forward":{}},{"tp":[{},{}]}))
    monkeypatch.setattr(probe,"make_plan",lambda c,m:plan)
    monkeypatch.setattr(probe,"model_record",lambda c,m:{"weight_sha256":"test","K":8})
    monkeypatch.setattr(probe,"load_pair",lambda *args:(d,dict(a)))
    (tmp_path/"1029_frozen_ids.json").write_text(json.dumps({"all":list(range(100)),"old_both_fail":list(range(93))}))
    count=0
    def bounded(fun,deadline):
        nonlocal count
        count+=1
        if count==3:raise BudgetExpired
        return fun()
    monkeypatch.setattr(probe,"limited",bounded)
    result={}
    def finish(out,p,items,rows,*args):
        result.update(protocol=p,summary=summarize(p,rows),items=items,rows=rows)
    monkeypatch.setattr(reporting,"finish",finish)
    probe.run_probe(Namespace(mode="quick",models="P4_K8",workers=1,run_id="partial_test",time_budget_sec=30,cache_root=tmp_path,report_root=tmp_path))
    assert result["protocol"]["partial"]["interrupted_method"]=="C" and [x["method"] for x in result["rows"]]==["A","B"]
    cov=next(x for x in result["summary"]["coverage"] if x["dataset"]=="tp" and x["scene"]=="ALL")
    assert (cov["planned"],cov["started"],cov["partial"],cov["unrun"],cov["common"])==(2,1,1,1,0)
