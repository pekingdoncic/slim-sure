import numpy as np
import pytest
from eval_pipelines.geometry import angles, category, grid, normalize, order_for, recover, sampson, spatial, threshold_norm
from eval_pipelines.eval_pose_ocv import homography_transform, hpatches, hpatches_summary, unified_pair
from eval_pipelines.metrics import aggregate, auc, migration, paired_bootstrap

def test_auc_boundaries():
    assert auc([5],(5,))==[0]
    assert auc([None,None],(5,))==[0]
    assert auc([0,0],(5,))==[100]
    assert auc([0,None],(5,))==[50]
    assert auc([2,2],(4,))==[62.5]

def test_essential_candidates():
    mask=np.ones((6,1),np.uint8)
    calls=[]
    def fake(E,x,y,K,**kwargs):
        saved=kwargs["mask"]; assert saved.sum()==6
        saved[:]=0; i=len(calls); calls.append(i)
        return [1,4,4][i],np.eye(3),np.array([[1.],[0],[0]]),saved
    best=recover(np.vstack([np.eye(3)]*3),np.zeros((6,2)),np.zeros((6,2)),mask,fake)
    assert best[0]==4 and best[-1]==1 and mask.all()
    k0=np.diag([500.,600.,1]); k1=np.diag([700.,800.,1])
    assert threshold_norm(k0,k1)==.5/650
    assert np.allclose(normalize([[500,600]],k0),[[1,1]])
    T=np.eye(4); T[0,3]=1
    assert angles(np.eye(3),[-1.,0,0],T)==(0,0)

def test_diagnostics():
    T=np.eye(4); T[0,3]=1
    cam={"K0":np.eye(3),"K1":np.eye(3),"T_0to1":T}
    p=np.array([[2.,2.],[1.,1.]])
    q=np.array([[12.,2.],[7.,3.]])
    valid,good=sampson(p,q,cam)
    assert valid.all() and good.tolist()==[True,False]
    assert grid(np.array([[0,0],[32,32],[65,65]]),[64,64])==(2,4)
    assert len({category(*args) for args in [(4,None,None),(5,None,None),(5,11,0),(5,0,11),(5,11,11),(5,10,10)]})==6
    assert unified_pair(dict(mkpts0=p,mkpts1=q),cam)["pose_deg"] is None

def test_homography():
    p=np.array([[0,0],[40,0],[0,30],[40,30],[15,18]],np.float32)
    H=np.array([[1.,0,2],[0,1,3],[0,0,1]])
    arr=dict(mkpts0=p,mkpts1=p+[2,3],native_idx=np.arange(5),mconf=np.ones(5))
    for scale in ("original","short480"):
        result=hpatches(arr,H,[100,90],[120,80],scale)
        assert result["status"]=="ok" and result["corner_error"]<1e-3
    T=np.diag([2.,3.,1]); assert np.allclose(homography_transform(H,T,T),[[1,0,4],[0,1,9],[0,0,1]])
    assert hpatches_summary([dict(group="viewpoint",corner_error=None)])["overall"]==[0.,0.,0.]

def test_trials_bootstrap():
    rows=[dict(id=str(i),scene=s) for i,s in enumerate(("1012","1026","1029"))]
    trials=[dict(id=r["id"],trial=j,pose_deg=0 if j==0 else None) for r in rows for j in range(5)]
    result=aggregate(trials,rows)
    assert result["mean"]==[20]*3 and result["sd"][0]==pytest.approx(44.72135955)
    left={r["id"]:[0,None] for r in rows}; right={k:[None,None] for k in left}
    b=paired_bootstrap(left,right,rows)
    assert np.allclose(b["ci95"],[[50]*3]*2)
    with pytest.raises(ValueError): paired_bootstrap(left,{},rows)
    assert paired_bootstrap(left,None,rows)["status"]=="NOT_APPLICABLE"
    with pytest.raises(ValueError): aggregate(trials[:-1],rows)
    assert migration({"a":"求解失败"},{"a":"双角达标"})["a"]["rescued"]

def test_order():
    r=dict(scene="1012",legacy_id="1012/1/2")
    p=np.array([[2,1],[3,4],[35,1],[37,2]])
    score=np.array([.1,.8,.8,.8])
    ix=np.arange(4)
    assert np.array_equal(order_for("r5",2,r,p,score,ix)[0],order_for("u5",2,r,p,score,ix)[0])
    assert order_for("u_score",0,r,p,score,ix)[0].tolist()==[1,2,3,0]
    assert spatial(p,score,ix).tolist()==[1,2,0,3]
