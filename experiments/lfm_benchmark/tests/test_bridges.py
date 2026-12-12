import h5py
import numpy as np
import pytest
from eval_pipelines.cache_io import commit
from eval_pipelines.dfsfm_bridge import OfflineH5Matcher
from eval_pipelines.hloc_bridge import convert, registrations, reverse_indices, write_features
from test_cache import fixture

def test_global_features(tmp_path):
    a=dict(mkpts0=np.array([[.49,.49],[.1,.2],[1.5,2.5]]),mkpts1=np.array([[3.1,4],[5.2,3],[8.1,2]]),
           native_idx=np.arange(3),mconf=np.array([.9,.8,.6]))
    b=dict(a,mkpts0=np.array([[.1,.2],[9,8],[1.5,2.5]]))
    pairs=[("a/im","b/im",a),("a/im","c/im",b)]
    f,m,s=convert(pairs)
    f2,m2,s2=convert(pairs[::-1])
    assert all(np.array_equal(v,f2[k]) for k,v in f.items())
    assert all(np.array_equal(v[0],m2[k][0]) for k,v in m.items())
    idx,score=m["a/im","b/im"]
    assert list(idx).count(-1)==1 and s["a/im","b/im"]["collisions"]==1
    rev,revscore=reverse_indices(idx,score,len(f["b/im"]))
    for i,j in enumerate(idx):
        if j>=0: assert rev[j]==i and revscore[j]==score[i]
    fp,mp,stats=write_features(tmp_path,"test",pairs)
    with h5py.File(fp,"r") as file: assert np.array_equal(file["a/im/keypoints"][:],f["a/im"])
    with h5py.File(mp,"r") as file: assert len(file)==2
    assert all(x["status"]=="NOT_RUN" for x in registrations().values())

def test_df(tmp_path):
    row,d=fixture("0",coarse=True)
    p=tmp_path/"offline.h5"
    commit(p,[row],[d],"infer","env")
    adapter=OfflineH5Matcher(p,[row],"infer","env")
    a,b=row["paths"]
    r=adapter.match(b,a,mode="DF_NATIVE",stride=8,allow_reverse=True)
    assert r["reverse_reuse"] and np.array_equal(r["mkpts0"],d[1]["coarse_kpts1"])
    result=adapter.first_stage([a,b],[(a,b)],mode="DF_UNIFIED",stride=4)
    assert result[0]["match_stage"]=="DF_UNIFIED" and np.all(result[0]["mkpts0"]%4==0)
    with pytest.raises(ValueError): adapter.first_stage([a],[(a,b)],mode="DF_UNIFIED",stride=4)
    row,d=fixture("1",0,False)
    p=tmp_path/"empty.h5";commit(p,[row],[d],"x","y")
    adapter=OfflineH5Matcher(p,[row],"x","y")
    with pytest.raises(LookupError): adapter.match(*row["paths"],mode="DF_NATIVE",stride=4)
    r=adapter.match(*row["paths"],mode="DF_UNIFIED",stride=4)
    assert r["mconf"] is None and r["mkpts0"].shape==(0,2)
