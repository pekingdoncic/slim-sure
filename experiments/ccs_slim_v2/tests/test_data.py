import cv2
import h5py
import numpy as np
from experiments.ccs_slim_v2.common import config,sha


def test_official_pool_build_access_order_and_resume_without_sealed_records(tmp_path,monkeypatch):
    from experiments.ccs_slim_v2.training import data as prep
    from experiments.lowtex_pro5000_hr_aug.data import dataset_adapter as legacy
    base=tmp_path/"md"; cache=tmp_path/"index_cache"
    official=base/"index/trainvaltest_list/train_list.txt"
    official.parent.mkdir(parents=True)
    name="devfixture_0.1_0.7";official.write_text(name+"\n")
    idx=base/"index/scene_info_0.1_0.7"/(name+".npz")
    idx.parent.mkdir(parents=True)
    raw=base/"train";raw.mkdir()
    images=[];depths=[]
    for n in range(3):
        images.append(f"{n}.png");depths.append(f"{n}.h5")
        assert cv2.imwrite(str(raw/images[-1]),np.full((9,16),30+n,np.uint8))
        with h5py.File(raw/depths[-1],"w") as fp:
            fp.create_dataset("depth",data=np.ones((9,16),np.float32))
    records=np.empty((4,2),object)
    for ix,(ab,overlap) in enumerate([((0,1),.5),((1,0),.6),((1,2),.5),((0,2),0.)]):
        records[ix]=[ab,overlap]
    np.savez(idx,pair_infos=records,image_paths=images,depth_paths=depths,
             intrinsics=np.stack([np.eye(3)]*3),poses=np.stack([np.eye(4)]*3))
    pool=dict(legal_rows=3,unique_unordered=2,split_sha256=sha(official),
              bins=[dict(bin=name,scene="train",legal_rows=3,local_layout_sha256=sha(idx),original_sha256=sha(idx))],
              scenes=[dict(scene="train",unique_unordered=2)])
    calls=[]
    def frozen(key):
        calls.append(key)
        return {"train_pool":pool,"megadepth_dev_pairs":[{"scene":"validation"}]}[key]
    monkeypatch.setattr(prep,"manifest",frozen)
    monkeypatch.setattr(legacy,"manifest",frozen)
    prep.prepare(base,cache)
    assert set(calls)=={"train_pool","megadepth_dev_pairs"}
    visits=legacy.TrainPool(base,cache,64,config("p3_v2"),stop=3)
    resume=legacy.TrainPool(base,cache,64,config("p3_route_ctrl"),start=1,stop=3)
    rows=[visits[i] for i in range(3)]
    order=np.arange(3,dtype=np.int32);np.random.default_rng([166,0]).shuffle(order)
    assert [r["row_id"] for r in rows]==order.tolist()
    assert len(set(r["pair_id"] for r in rows))==2 and rows[0]["depth0"].shape==(64,64)
    assert [(resume[i]["position"],resume[i]["row_id"]) for i in range(2)]==[(1,order[1]),(2,order[2])]
