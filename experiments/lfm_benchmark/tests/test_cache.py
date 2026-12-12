from copy import deepcopy
import h5py
import numpy as np
import pytest
from common import digest, locked, sha
from eval_pipelines.cache_io import COORD, chunk_rows, commit, instances, merge, receipt_path, reverse, validate, verify, view

def fixture(label,n=2,score=True,coarse=False):
    paths=[label+"/a",label+"/b"]
    row=dict(id=digest(paths),paths=paths,wh=[[24,12],[24,12]],direction="0to1",ordinal=int(label))
    xy=np.arange(2*n,dtype=np.float32).reshape(n,2)
    arrays=dict(mkpts0=xy,mkpts1=xy+1,native_idx=np.arange(n,dtype=np.int32)*2)
    if score: arrays["mconf"]=np.ones(n,np.float32)
    from adapters.base import endpoint
    end=endpoint([24,12],[24,12],[24,12])
    meta=dict(row=row,raw_count=2*n,valid_count=n,removed_count=n,status="OK" if n else "EMPTY_MATCH",
              coordinate_system=COORD,filter_rule="synthetic alternate",has_conf=score,confidence_definition="test",
              ends=[end,end],K=[0,1],cameras=["a","b"],T_0to1=[[1,0,0,1],[0,1,0,0],[0,0,1,0],[0,0,0,1]])
    if coarse: 
        arrays.update(coarse_kpts0=xy,coarse_kpts1=xy+1,coarse_conf=np.ones(n,np.float32))
        meta.update(coarse_stage="native_coarse",coarse_stride=8)
    return row,(meta,arrays)

def test_shards_recovery(tmp_path):
    r0,d0=fixture("0",coarse=True)
    r1,d1=fixture("1",0,False)
    p,q,joined=(tmp_path/k for k in ("r0.h5","r1.h5","matches.h5"))
    (tmp_path/"r0.h5.powerloss.partial").write_bytes(b"x")
    commit(p,[r0],[d0],"infer","env")
    before=sha(p)
    commit(p,[r0],[d0],"infer","env")
    assert sha(p)==before
    with pytest.raises(ValueError): verify(p,[r0],"changed","env")
    with pytest.raises(ValueError): verify(p,[r0],"infer","environment2")
    with pytest.raises(ValueError): merge(joined,[(p,[r0])],[r0,r1],"infer","env")
    with pytest.raises(ValueError): merge(joined,[(p,[r0]),(p,[r0])],[r0,r1],"infer","env")
    commit(q,[r1],[d1],"infer","env")
    merge(joined,[(q,[r1]),(p,[r0])],[r0,r1],"infer","env")
    result=verify(joined,[r0,r1],"infer","env")
    assert list(result)==[r0["id"],r1["id"]]
    assert "mconf" not in result[r1["id"]][1]
    m,a=reverse(*result[r0["id"]],allow=True)
    assert m["K"]==[1,0] and m["T_0to1"][0][3]==-1 and np.array_equal(a["coarse_kpts0"],d0[1]["coarse_kpts1"])
    with pytest.raises(PermissionError): reverse(*d0)
    with pytest.raises(LookupError): view(d1[1],"score")
    with locked(q.with_suffix(".lock")):
        with pytest.raises(BlockingIOError): commit(q,[r1],[d1],"infer","env")
    with h5py.File(q,"r+") as h: h.attrs["complete"]=False
    with pytest.raises(ValueError): verify(q,[r1],"infer","env")

def test_bad_arrays():
    r,(m,a)=fixture("0")
    for bad in (dict(a,native_idx=np.array([1,1],np.int32)),dict(a,mkpts1=np.zeros((0,2),np.float32)),dict(a,mkpts0=a["mkpts0"]*np.nan)):
        with pytest.raises(ValueError): validate(r,m,bad)
    with pytest.raises(ValueError): validate(r,dict(m,removed_count=0),a)
    assert np.array_equal(view(a,"top-1000")["native_idx"],a["native_idx"])
    assert len(instances([dict(r,bag="b1"),dict(r,bag="b2")])[r["id"]])==2

def test_chunks_index(tmp_path):
    data=[fixture(str(i)) for i in range(5)]
    rows=[r for r,d in data]
    assert [len(c) for c in chunk_rows(rows,2)]==[2,2,1]
    p=tmp_path/"part.h5"
    commit(p,rows,[d for r,d in data],"x","y")
    index=merge(tmp_path/"large.h5",[(p,rows)],rows,"x","y",index_only=True)
    assert len(index)==5 and not (tmp_path/"large.h5").exists()
