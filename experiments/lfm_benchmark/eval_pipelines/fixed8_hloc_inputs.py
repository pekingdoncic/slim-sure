"""Two-pass 1 px HLoc conversion over verified image-pair shards."""
import csv
from functools import lru_cache
from pathlib import Path
import tempfile
import time

import h5py
import numpy as np
from common import dump, inside, read_json, sha
from eval_pipelines.fixed8_df_inputs import SceneInputs
from eval_pipelines.hloc_bridge import pixels

def pack(points, wh):
    p = pixels(points)
    if np.any(p < -1) or np.any(p > np.asarray(wh)) or (wh[0]+2)*(wh[1]+2)>2**32:
        raise ValueError("point outside supported native pixel range")
    return ((p[:,0]+1)*(wh[1]+2)+p[:,1]+1).astype(np.uint32)

def unpack(keys, wh):
    v=keys.astype(np.int64); base=wh[1]+2
    return np.column_stack((v//base-1,v%base-1)).astype(np.float32)

def assign(src, dst, score, native_idx, count, keep=None):
    original=np.arange(len(src))
    if keep is not None:
        original=original[keep]
    perm=np.lexsort((native_idx[original],dst[original],src[original],-score[original]))
    vector=np.full(count,-1,np.int32)
    conf=np.zeros(count,np.float32)
    used=set()
    for j in original[perm]:
        a,b=int(src[j]),int(dst[j])
        if vector[a] == -1 and b not in used:
            vector[a]=b
            conf[a]=score[j]
            used.add(b)
    return vector,conf,len(used)

def key_for(domain,name):
    if domain=="aachen":
        prefix="images/images_upright/"
        if not name.startswith(prefix):raise ValueError("unexpected Aachen image")
        return name[len(prefix):]
    return name

def convert(out,domain,work):
    from hloc.utils.parsers import names_to_pair
    index=SceneInputs(out,domain)
    inv=index.archive["images"]; rows=index.rows; units=index.archive["units"]
    names=sorted(inv); number={name:i for i,name in enumerate(names)}
    folder=inside(work/"localization"/domain);folder.mkdir(parents=True,exist_ok=True)
    pass1=folder/"features_receipt.json"; final=folder/"bridge_receipt.json"
    if final.exists():
        return read_json(final)
    block_count=(len(rows)+19)//20
    def raw(block):
        while not index.ready({"pair_ordinals":[20*block]}):
            time.sleep(22)
        return index.chunk(block)
    if not pass1.is_file():
        spool=Path(tempfile.mkdtemp(prefix="pixel-spool-",dir=folder))
        for block in range(block_count):
            chunk=raw(block); pieces={}
            for row in rows[20*block:20*block+20]:
                _,a=chunk[row["id"]]
                for i,n in enumerate(row["paths"]):
                    packed=pack(a["mkpts"+str(i)],inv[n]["wh"])
                    pieces.setdefault(n,[]).append(packed)
            for n,v in pieces.items():
                with (spool/f"{number[n]}.bin").open("ab") as fd:
                    np.concatenate(v).tofile(fd)
            if block%50==0:
                dump(out/(domain+"_bridge_progress.json"),dict(phase="collect_pixels",blocks=block+1,total=block_count))
        fp=spool/"features.h5"
        with h5py.File(fp,"x") as features:
            for n in names:
                file=spool/f"{number[n]}.bin"
                packed=np.unique(np.fromfile(file,dtype=np.uint32))
                if len(packed)>=2**31:
                    raise OverflowError(n)
                g=features.create_group(key_for(domain,n))
                g.create_dataset("keypoints",data=unpack(packed,inv[n]["wh"]),compression="lzf")
                g.create_dataset("sorted_pixel_keys",data=packed,compression="lzf")
        dump(pass1,dict(infer_hash=index.binding["infer_hash"],features=str(fp),features_sha256=sha(fp),images=len(names)))
    first=read_json(pass1)
    if first["infer_hash"]!=index.binding["infer_hash"]:raise ValueError("unexpected feature dictionary identity")
    fp=inside(first["features"])
    if sha(fp)!=first["features_sha256"]:raise ValueError("feature dictionary checksum mismatch")
    dest=Path(tempfile.mkdtemp(prefix="matches-",dir=folder))
    mp=dest/"matches.h5"; csvpath=dest/"conversion.csv"; dbpairs=dest/"database_pairs.txt"; qpairs=dest/"query_pairs.txt"
    totals={"input":0,"kept":0,"strict_scan_boundary_dropped":0,"source_same_cell":0,"target_same_cell":0,"unmatched":0}
    with h5py.File(fp,"r") as features,h5py.File(mp,"x") as matches,csvpath.open("w",newline="") as stats,dbpairs.open("w") as db,qpairs.open("w") as query:
        @lru_cache(maxsize=70)
        def keys(n):
            return features[key_for(domain,n)]["sorted_pixel_keys"][:]
        writer=csv.DictWriter(stats,fieldnames=["ordinal","stage","source","target",*totals,"max_source_px","max_target_px"])
        writer.writeheader()
        for block in range(block_count):
            chunk=raw(block)
            for row in rows[20*block:20*block+20]:
                _,a=chunk[row["id"]]
                s,t=row["paths"]; v0=keys(s);v1=keys(t)
                packed=[pack(a["mkpts"+str(i)],inv[n]["wh"]) for i,n in enumerate((s,t))]
                src,dst=[np.searchsorted(v,k) for v,k in zip((v0,v1),packed)]
                if not np.array_equal(v0[src],packed[0]) or not np.array_equal(v1[dst],packed[1]):
                    raise ValueError("unregistered pixel in second pass")
                coords=[unpack(k,inv[n]["wh"]) for k,n in zip(packed,(s,t))]
                keep=None; rejected=0
                if domain=="inloc":
                    keep=np.all((coords[1]>0) & (coords[1]<np.asarray(inv[t]["wh"])-1),axis=1)
                    rejected=len(keep)-int(keep.sum())
                arr,conf,count=assign(src,dst,a["mconf"],a["native_idx"],len(v0),keep)
                sn,tn=key_for(domain,s),key_for(domain,t)
                g=matches.create_group(names_to_pair(sn,tn))
                g.create_dataset("matches0",data=arr,compression="lzf")
                g.create_dataset("matching_scores0",data=conf,compression="lzf")
                (db if row["stage"]=="database" else query).write(sn+" "+tn+"\n")
                values=dict(input=len(src),kept=count,strict_scan_boundary_dropped=rejected,
                            source_same_cell=len(src)-len(np.unique(src)),target_same_cell=len(dst)-len(np.unique(dst)),
                            unmatched=len(v0)-count)
                for k in totals:totals[k]+=values[k]
                offsets=[float(np.linalg.norm(c-a["mkpts"+str(i)],axis=1).max()) if len(c) else 0. for i,c in enumerate(coords)]
                writer.writerow(dict(ordinal=row["ordinal"],stage=row["stage"],source=sn,target=tn,**values,max_source_px=offsets[0],max_target_px=offsets[1]))
            if block%50==0:
                dump(out/(domain+"_bridge_progress.json"),dict(phase="assign_matches",blocks=block+1,total=block_count))
    res=dict(dataset=domain,infer_hash=first["infer_hash"],images=len(names),pairs=len(rows),queries=len(units),features=str(fp),matches=str(mp),
             database_pairs=str(dbpairs),query_pairs=str(qpairs),stats=str(csvpath),totals=totals,
             files_sha256={str(f):sha(f) for f in (fp,mp,dbpairs,qpairs,csvpath)},code_sha256=sha(__file__),
             retention=totals["kept"]/totals["input"] if totals["input"] else 0)
    dump(final,res);dump(out/(domain+"_bridge.json"),res)
    return res
