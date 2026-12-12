import argparse
import numpy as np
import pytest
from access_policy import Access
from adapters.base import endpoint, gpu_rows, method_assignments, partitions, project
from adapters.infer_slim import request
from common import ROOT

def test_live_preprocessing():
    import sys
    sys.path.insert(0,str(ROOT))
    from experiments.lowtex_pro5000_hr_aug.data.pad32_adapter import prepare
    from experiments.lowtex_pro5000_hr_aug.evaluation.eval_hr import matched_original
    import torch
    images=[np.full((73,183),255,np.uint8),np.zeros((92,31),np.uint8)]
    inputs,plans=prepare(images,[np.eye(3)]*2,832,valid_1216=1200)
    assert inputs["image0"].dtype==torch.float32 and inputs["image0"].max()==1
    assert inputs["mask0"].shape==(104,104)
    data={}
    metadata=[]
    for i,p in enumerate(plans):
        m=endpoint([p.w,p.h],[p.rw,p.rh],[832,832],padding=(0,0,832-p.rw,832-p.rh))
        metadata.append(m)
        q=np.array([[7.2,9.6],[p.w/2,p.h/2]])
        assert np.max(np.abs(project(q,m["T_original_to_input"])-p.to_network(q)))<1e-8
        valid=p.to_network(q)
        data["fine_coord_"+str(i)]=torch.tensor(np.vstack([valid,[-1,-1]]),dtype=torch.float32)
    x,y,idx=matched_original(data,plans,return_ids=True)
    assert idx.tolist()==[0,1]
    for i,arr in enumerate([x,y]):
        net=data["fine_coord_"+str(i)].numpy()[:2]
        computed=project(net,np.linalg.inv(metadata[i]["T_original_to_input"]))
        assert np.max(np.abs(computed-arr))<1e-3

def test_asymmetric_roundtrip():
    m=endpoint([195,73],[161,62],[192,96],padding=(3,5,28,29),crop=(1,2))
    a=np.array([[0,0],[133.27,49.2],[194,72]])
    T=m["T_original_to_input"]
    assert np.max(np.abs(project(project(a,T),np.linalg.inv(T))-a))<1e-3

def test_scheduling():
    assert [len(r) for r in partitions(list(range(9)))]==[5,4]
    assert method_assignments(["a","b"],[2,3])=={"a":2,"b":3}
    inv={"devices":{"rc":0,"stdout":"0, UUID, GPU, v, 76000, 30000, 0"},"jobs":{"rc":0,"stdout":"UUID, 1, 20"}}
    assert not gpu_rows(inv)[0]["idle"]

def test_direct_worker_denied(tmp_path):
    with pytest.raises(PermissionError): request(argparse.Namespace(plan="tp_dev",world_size=2,rank=0,model="s832"))
    with pytest.raises(PermissionError): request(argparse.Namespace(plan="tp_dev_smoke9",world_size=3,rank=0,model="s832"))
