import os
from types import SimpleNamespace
import numpy as np
import pytest
from experiments.ccs_slim_v2_diag.diag.protocol import cohort,receipt,verified
from experiments.ccs_slim_v2_diag.diag.metrics import aggregate,sampson,coverage,pose

def test_fixed_ids_and_coverage():
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    tp=[dict(scene=s,pair_id=f"{s}/{i}") for s in ("1012","1026","1029") for i in range(100)]
    md=[dict(scene=str(s),pair_id=str(i)) for s in range(8) for i in range(32)]
    assert len(cohort(tp,"tp","smoke"))+len(cohort(md,"md","smoke"))==8
    assert len(cohort(tp,"tp","full"))==300 and len(cohort(md,"md","full"))==256
    with pytest.raises(ValueError):cohort(tp+[dict(scene="other",pair_id="x")],"tp","smoke")
    rows=[dict(scene_id=s,pair_id=str(i),n_matches=0,pose_error=e) for i,(s,e) in enumerate([("a",0),("b",None),("b",None)])]
    keys=[(r["scene_id"],r["pair_id"]) for r in rows]
    a,g=aggregate(rows,keys,"md")
    assert a["complete"] and a["md_auc10"]==50 and a["md_pooled_auc10"]==pytest.approx(100/3)
    assert not aggregate(rows,keys+[("b","3")],"md")[0]["complete"]

def test_original_pixels_and_failed_solver():
    k=np.diag([100.,100.,1.]); t=np.eye(4);t[0,3]=1
    p=np.array([[10.,10.],[20.,20.],[0.,2.]])
    q=p+[[10,0],[0,3],[0,1.3]]
    assert sampson(p,q,k,k,t)==(2,3,False)
    assert sampson(p*2,q*2,np.diag([2,2,1])@k,np.diag([2,2,1])@k,t,2)==(2,3,False)
    assert sampson(p[:0],q[:0],k,k,t)==(0,0,False)
    assert sampson(p,q,k,k,np.eye(4))==(0,0,True)
    assert coverage(np.array([[0,0],[31,31],[32,31],[33,33],[-1,0],[64,64]]),(33,33))==(2,4)
    assert pose(dict(scene="s",pair_id="0",K0=k,K1=k,T_0to1=t),p,q)["solver_status"]=="insufficient_matches"

def test_receipt_rejects_partial_or_corrupt(tmp_path):
    p=tmp_path/"r.json";receipt(p,"full",{"a":1});assert verified(p,"full")
    assert not verified(p,"smoke")
    p.write_text(p.read_text().replace('"a": 1','"a": 2'));assert not verified(p,"full")
