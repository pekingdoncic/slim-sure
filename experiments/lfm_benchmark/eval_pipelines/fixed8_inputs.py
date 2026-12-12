"""Frozen inputs for the named fixed8 formal two-view evaluation."""
import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from access_policy import relative, registered
from common import BASE, ROOT, digest, dump, inside, read_json, sha

AUDIT = BASE / "results/dataset_readiness_20261210T012310Z_147471"
ASSETS = BASE / "work/benchmark_assets"
DATA = ROOT / "data"
ARCHIVE = ROOT / "experiments/lowtex_pro5000_hr_aug/manifests"
SUBPATHS = {"md": "megadepth", "hp": "hpatches-sequences-release", "sn": "scannet"}
BROKEN = "v_grace/4.ppm"
SN_SHA = {"test.npz": "b982b9c1f762e7d31af552ecc1ccf1a6add013197f74ec69c84a6deaa6f580ad",
          "intrinsics.npz": "25ac102c69e2e4e2f0ab9c0d64f4da2b815e0901630768bdfde30080ced3605c"}

def datafile(domain,name):
    name=relative(name)
    if domain=="hp" and name==BROKEN:
        recovery=inside(ASSETS/"hpatches"/name)
        if recovery.is_file(): return recovery
    return registered(DATA/SUBPATHS[domain],name)

def index_dir():
    for folder in [DATA/"scannet/index/scene_data/val_list", DATA/"scannet/index",DATA/"scannet",DATA/"assets/scannet_test_1500",ROOT/"assets/scannet_test_1500",ASSETS/"scannet_test_1500"]:
        if all((folder/name).is_file() and sha(folder/name)==h for name,h in SN_SHA.items()):
            return folder
    raise FileNotFoundError("ScanNet-1500: verified test.npz and intrinsics.npz were not found")

def one_hash(path):
    return sha(path)

def from_md():
    stats=read_json(AUDIT/"md.json")
    if sha(AUDIT/"md.json")!="3fb3d6278e53b91f17877bfb82537f39a454e7996a1ee24393b5e484dbbbb892":raise ValueError("unrecognized readiness inventory")
    root=DATA/SUBPATHS["md"]
    groups=(root/"index/trainvaltest_list/val_list.txt").read_text().split()
    by_name={v["bin"]:v["adapted_sha"] for v in stats["domain_bins"]}
    if groups!=list(by_name): raise ValueError("changed MegaDepth group order")
    for group in groups:
        index=registered(root,"index/scene_info_val_1500_no_sfm/"+group+".npz")
        if sha(index)!=by_name[group]:raise ValueError("adapted index changed")
        with np.load(index,allow_pickle=True) as z:
            infos,names,ks,poses=[z[k] for k in ("pair_infos","image_paths","intrinsics","poses")]
        if len(infos)!=300:raise ValueError("unexpected MegaDepth bin size")
        for j,row in enumerate(infos):
            a,b=map(int,row[0]);T=np.asarray(poses[b],float)@np.linalg.inv(np.asarray(poses[a],float))
            yield group.split("_")[0],f"{group}/{j}",["test/"+str(names[k]) for k in (a,b)],dict(K0=ks[a].tolist(),K1=ks[b].tolist(),T_0to1=T.tolist())

def from_hp():
    mf=ARCHIVE/"general_test_indices.json"
    if sha(mf)!="5db5d22b60f7a12125358208944131264197d6463306a623e5e6e5787f1734b0":raise ValueError("HPatches index changed")
    prefix=Path("data")/SUBPATHS["hp"]
    for triplet in read_json(mf)["hpatches"]:
        a,b,h=[str(Path(q).relative_to(prefix)) for q in triplet]
        scene=Path(a).parent.name
        H=np.loadtxt(datafile("hp",h))
        yield scene,scene+"/"+Path(b).stem,[a,b],dict(H=H.tolist(),group="illumination" if scene.startswith("i_") else "viewpoint")

def from_sn():
    folder=index_dir(); root=DATA/SUBPATHS["sn"]
    with np.load(folder/"test.npz") as z, np.load(folder/"intrinsics.npz") as cameras:
        for j,(scene,sub,a,b) in enumerate(z["name"]):
            name=f"scene{int(scene):04d}_{int(sub):02d}"; prefix=f"test/{name}"
            paths=[f"{prefix}/color/{int(stem)}.jpg" for stem in (a,b)]
            poses=[np.loadtxt(registered(root,f"{prefix}/pose/{int(stem)}.txt")) for stem in (a,b)]
            K=np.asarray(cameras[name],float).reshape(3,3)
            ks=[]
            for p in paths:
                with Image.open(datafile("sn",p)) as im:w,h=im.size
                ks.append((np.diag([w/640,h/480,1])@K).tolist())
            yield name,str(j),paths,dict(K0=ks[0],K1=ks[1],T_0to1=(np.linalg.inv(poses[1])@poses[0]).tolist())

def freeze(out,domain):
    images={};rows=[];geometry={};errors={}
    gen={"md":from_md,"hp":from_hp,"sn":from_sn}[domain]
    for scene,label,paths,geo in gen():
        key=digest(paths)
        if key in geometry:raise ValueError("duplicate oriented image pair")
        for name in paths:
            if name in images:continue
            p=datafile(domain,name)
            size=[0,0]
            try:
                with Image.open(p) as im:
                    size=list(im.size)
                    if domain=="hp" and name==BROKEN: im.load()
                images[name]=dict(wh=size,sha256=one_hash(p))
            except (OSError,ValueError) as exc:
                if domain!="hp" or name!=BROKEN:raise
                errors[name]=type(exc).__name__+": "+str(exc)
                images[name]=dict(wh=size,sha256=one_hash(p) if p.is_file() else None)
        rows.append(dict(dataset=domain,split="test",scene=scene,label=label,id=key,paths=paths,direction="0to1",ordinal=len(rows),wh=[images[p]["wh"] for p in paths]))
        geometry[key]=geo
    if len(rows)!={"md":1500,"hp":580,"sn":1500}[domain]:raise ValueError("frozen denominator mismatch")
    value=dict(dataset=domain,rows=rows,geometry=geometry,images=images,input_errors=errors)
    path=inside(out/(domain+"_inputs.json"))
    if path.exists() and read_json(path)!=value:raise ValueError("run input data changed; use a new input identity")
    dump(path,value)
    return value
