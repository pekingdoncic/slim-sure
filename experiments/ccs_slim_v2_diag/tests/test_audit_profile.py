import numpy as np
import pytest
from experiments.ccs_slim_v2_diag.diag.profile_latency import Timeline,STAGES,NATIVE,increments,summary,peak_gib
from experiments.ccs_slim_v2_diag.diag.audit_false_positives import classify,summarize,deletions,oracle_pair,oracle_summary

def test_exclusive_clock_and_delta():
    t=Timeline(clock=iter(i/1000 for i in range(7)).__next__);t.mark("other_postprocess")
    with t.span("backbone"):pass
    with t.span(NATIVE):pass
    seg=t.finish()
    assert seg["total"]==pytest.approx(5) and sum(seg[k] for k in STAGES)==pytest.approx(5)
    assert seg[NATIVE]==seg["bbr_sparse_logits_softmax"]==pytest.approx(1)
    a=[dict(pair_id="a",repeat=0,segments=seg)]
    assert summary(a)["backbone"]["share_pct"]==pytest.approx(20)
    assert all(x["pct"] is None for x in increments(a,[]).values())
    assert all(x["pct"] is None for x in increments(a,a).values())
    assert peak_gib(None) is None

def test_visibility_boundaries_and_denominators():
    p=np.array([[2.,1.],[3.,1.],[4.,1.],[5.,1.],[6.,1.],[7.,1.],[8.,1.],[9.,1.]])
    q=p.copy();q[1,0]+=2;q[2,0]+=10
    a=np.ones((4,11));b=a.copy();a[1,5]=0;b[1,6]=0;b[1,7]=.5;b[1,8]=2
    t=np.eye(4)
    def compute(t):
        return classify(p,q,a,b,np.eye(3),np.eye(3),t,(11,4),(9,4),np.ones(2),.05,.01)
    v=compute(t)
    assert v["category"].tolist()==[0,1,2,4,4,3,4,3]
    assert list(v["reason"][3:])==["source_depth_invalid","target_depth_missing","occluded","in_front_of_depth","outside_target"]
    assert np.isnan(v["epe"][5])
    t[2,3]=-2;assert compute(t)["reason"][0]=="behind_camera"
    record=dict(**v,band=np.arange(8)%2,confidence=np.arange(8,dtype=float))
    stats=summarize([dict(fine=record,coarse=record)])
    for band in ("all","LT","Other"):
        cells=[r for r in stats if r["level"]=="fine" and r["band"]==band]
        assert sum(r["pct_known"] or 0 for r in cells)==pytest.approx(100)
        assert sum(r["pct_all"] for r in cells)==pytest.approx(100)
    ids=list(deletions(v["category"],"s","0"));assert ids[1][2].tolist()==[0,1,2,3,4,6]
    for x,y in zip(ids[2:],list(deletions(v["category"],"s","0"))[2:]):
        assert len(x[2])==6 and np.array_equal(x[2],y[2])

def test_oracle_failed_pair_stays_in_denominator():
    meta=dict(scene="s",pair_id="0",K0=np.eye(3),K1=np.eye(3),T_0to1=np.eye(4))
    p=np.zeros((4,2));rows=oracle_pair(meta,p,p,np.array([3,4,0,1]))
    out=oracle_summary(rows,[("s","0")])
    assert len(rows)==7 and all(r["failures"]==1 and r["pairs"]==1 for r in out)
    assert out[1]["md_auc10_B_minus_C"]==0 and all(r["removed"]==1 for r in out[1:])


def test_oracle_report_distinguishes_random_mean_from_best(tmp_path):
    from experiments.ccs_slim_v2_diag.diag.protocol import write
    from experiments.ccs_slim_v2_diag.diag.report import render

    run = tmp_path / "full" / "case"
    run.mkdir(parents=True)
    write(run / "status.json", {"mode": "full", "status": "COMPLETE"})
    below_best = {
        "model": "below_best", "arm": "B", "md_auc10": 73.7,
        "md_auc10_B_minus_A": 0.02, "md_auc10_B_minus_C": 0.3,
        "md_auc10_C_max": 74.6,
    }
    above_best = dict(below_best, model="above_best", md_auc10_C_max=73.5)
    write(run / "results.json", {"dustbin_pose_oracle": [below_best, above_best]})
    render(run)
    report = (run / "DIAGNOSIS_REPORT.md").read_text()
    detail = next(line for line in report.splitlines() if line.startswith("below_best 的"))
    assert "均值为 +0.300" in detail
    assert "最高分为 -0.900" in detail
    assert "本组数据不足以优先引入" in detail
    detail = next(line for line in report.splitlines() if line.startswith("above_best 的"))
    assert "最高分为 +0.200" in detail
    assert "支持后续验证" in detail
