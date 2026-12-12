"""Verify nine input identities and coordinate mappings; render in the true model canvas."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server_guard import require_server
ROOT=require_server()
import argparse
import hashlib
import os
from access_policy import Access
from adapters.base import cache_root,endpoint,project
from adapters.import_legacy_cache import legacy
from common import BASE, dump, inside, locked, log, read_json, rundir, sha, table

def main(out,access):
    import cv2
    import numpy as np
    sys.path.insert(0,str(ROOT))
    from experiments.lowtex_pro5000_hr_aug.data.pad32_adapter import prepare
    cv2.setNumThreads(1)
    os.environ["LFM_PAIR_ACCESS_JOURNAL"]=str(inside(out/"access.jsonl"))
    folder=inside(out/"coordinates"); folder.mkdir(exist_ok=True)
    rows=access.manifest["rows"]
    actual=None
    binding=inside(out/"inference_binding.json")
    if binding.exists() and (out/"cache_manifest.json").exists() and read_json(out/"cache_manifest.json").get("path"):
        from eval_pipelines.cache_io import verify
        b=read_json(binding)
        actual=verify(cache_root(b["infer_hash"])/"matches.h5",rows,b["infer_hash"],b["environment"])
    saved=set(); evidence=[]; hashes={}
    for row in rows:
        paths=access.images(row)
        content=[p.read_bytes() for p in paths]
        hashes[row["id"]]=[hashlib.sha256(v).hexdigest() for v in content]
        history,receipt,_=legacy(access,row,"S832")
        if hashes[row["id"]]!=receipt["audit"]["image_sha"]: raise ValueError("image differs from known S832 input")
        imgs=[cv2.imdecode(np.frombuffer(v,np.uint8),cv2.IMREAD_GRAYSCALE) for v in content]
        if any(x is None or list(x.shape[::-1])!=row["wh"][i] for i,x in enumerate(imgs)): raise ValueError("invalid image or dimensions")
        data,plans=prepare(imgs,[np.eye(3)]*2,832,valid_1216=1200)
        points=[history[k] for k in ("p","q")] if actual is None else [actual[row["id"]][1][k] for k in ("mkpts0","mkpts1")]
        canvases=[]; xy=[]; max_error=0.; transforms=[]
        for i,(plan,pts) in enumerate(zip(plans,points)):
            active=[plan.rw,plan.rh]
            if active!=receipt["audit"]["active_wh"][i]: raise ValueError("historical active dimensions differ")
            t=endpoint(row["wh"][i],active,[832,832],padding=(0,0,832-plan.rw,832-plan.rh))
            mapped=project(pts,t["T_original_to_input"])
            if len(pts):
                max_error=max(max_error,float(np.max(np.abs(mapped-plan.to_network(pts)))),float(np.max(np.abs(plan.to_original(mapped)-pts))))
                if np.any(mapped<-.001) or np.any(mapped>np.array(active)+.001): raise ValueError("match in padding")
            transforms.append(t)
            im=np.uint8(np.clip(data["image"+str(i)][0].numpy()*255,0,255))
            canvas=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
            cv2.rectangle(canvas,(0,0),(plan.rw-1,plan.rh-1),(0,220,0),3)
            canvases.append(canvas); xy.append(mapped)
        if max_error>1e-3: raise ValueError("coordinate discrepancy")
        label="current_gpu" if actual is not None else "archived_S832"
        image_name=""
        if row["scene"] not in saved:
            image_name=row["scene"]+"_"+label+".png"
            canvas=np.hstack(canvases)
            for index in np.linspace(0,len(xy[0])-1,min(len(xy[0]),60),dtype=int):
                a,b=(np.rint(x[index]).astype(int) for x in xy)
                b[0]+=832
                color=(int(65+(index*71)%165),int(70+(index*47)%160),int(80+(index*23)%150))
                cv2.line(canvas,tuple(a),tuple(b),color,1,cv2.LINE_AA)
                for v in (a,b): cv2.circle(canvas,tuple(v),3,color,-1)
            cv2.putText(canvas,label+" | "+row["legacy_id"]+" | green = valid area",(12,32),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,255,255),2)
            if not cv2.imwrite(str(inside(folder/image_name)),canvas): raise OSError(image_name)
            saved.add(row["scene"])
        evidence.append(dict(id=row["id"],legacy_id=row["legacy_id"],points_source=label,max_difference_px=max_error,ends=transforms,
                             n=len(xy[0]),figure="coordinates/"+image_name if image_name else None))
    dump(out/"input_hashes.json",hashes); dump(out/"coordinate_check.json",evidence)
    print(dict(images=len({x for pair in hashes.values() for x in pair}),pairs=len(evidence),source=label,
               max_difference_px=max(x["max_difference_px"] for x in evidence),figures=len(saved)))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--run-id",required=True)
    out=rundir(p.parse_args().run_id)
    with locked(out/"session.lock"): main(out,Access())
