"""Quantize verified matches globally and localize every frozen query with the pinned HLoc backend."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import time

from server_guard import require_server
require_server()
from common import BASE,dump,inside,locked,read_json,rundir,safe_name,sha,table
from eval_pipelines.fixed8_multiview import dataset_root
from eval_pipelines.fixed8_hloc_inputs import convert

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id",type=safe_name,required=True)
    p.add_argument("--domain",choices=("inloc","aachen"),required=True)
    args=p.parse_args(); domain=args.domain;out=rundir(args.run_id);work=inside(BASE/"work"/args.run_id)
    r=read_json(out/"request.json")
    if domain not in r["datasets"] or not r["formal_test_requested_by_user"]:raise PermissionError("missing run authorization")
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    sys.path.insert(0,str(BASE/"work/benchmark_assets/software/pinned/hloc"))
    import h5py
    import numpy as np
    import pycolmap
    from hloc import localize_sfm,localize_inloc,triangulation
    from hloc.utils.parsers import parse_image_lists
    with locked(out/(domain+"_localization.lock")):
        while not (out/(domain+"_binding.json")).is_file():
            time.sleep(30)
        bridge=convert(out,domain,work)
        fp,mp=map(Path,(bridge["features"],bridge["matches"]))
        if any(sha(inside(path))!=v for path,v in bridge["files_sha256"].items()):
            raise ValueError("HLoc bridge files changed")
        arch=read_json(out/(domain+"_inputs.json"));units=arch["units"]
        folder=inside(work/"localization"/domain);markers=folder/"poses";markers.mkdir(exist_ok=True)
        map_stats={};overlay=None
        if domain=="aachen":
            dataset=dataset_root(domain)
            source=dataset/"3D-models/aachen_v_1_1";images=dataset/"images/images_upright"
            map_receipt=folder/"map_receipt.json"
            if map_receipt.exists():
                mr=read_json(map_receipt)
                if mr["feature_hash"]!=bridge["files_sha256"][str(fp)]:raise ValueError("reference-map feature identity")
                reconstruction=pycolmap.Reconstruction(inside(mr["model"]))
            else:
                model=Path(tempfile.mkdtemp(prefix="triangulated-map-",dir=folder))
                reconstruction=triangulation.main(model,source,images,Path(bridge["database_pairs"]),fp,mp,
                    mapper_options={"num_threads":4})
                if reconstruction is None:raise RuntimeError("no Aachen map")
                mr=dict(model=str(model),feature_hash=bridge["files_sha256"][str(fp)],images=reconstruction.num_reg_images(),
                        points3D=reconstruction.num_points3D(),pairs=arch["details"]["db_unique_unordered"])
                dump(map_receipt,mr)
            map_stats=mr
            cameras=dict(parse_image_lists(dataset/"queries/*_time_queries_with_intrinsics.txt",with_intrinsics=True))
            if set(cameras)!={u["query"] for u in units}:raise ValueError("Aachen query intrinsics coverage")
            dbids={im.name:i for i,im in reconstruction.images.items()}
            localizer=localize_sfm.QueryLocalizer(reconstruction,{"estimation":{"ransac":{"max_error":12}}})
        else:
            overlay=inside(read_json(out/"inloc_alignment_recovery.json")["overlay"])
        result=[]
        with h5py.File(fp,"r") as features,h5py.File(mp,"r") as matches:
            for i,u in enumerate(units):
                q=u["query"];marker=markers/f"query_{i:04d}.json"
                if not marker.exists():
                    extra={};pose=None
                    if domain=="inloc":
                        # get the exact HLoc return, including true solver failure on no pose.
                        try:
                            ret,_,_,xyz,_,n=localize_inloc.pose_from_cluster(overlay,q,u["names"],features,matches)
                            extra.update(scan_correspondences=len(xyz),image_matches=int(n))
                        except TypeError as e:
                            import traceback
                            frame=traceback.extract_tb(e.__traceback__)[-1]
                            if Path(frame.filename).name!="localize_inloc.py" or frame.line!='ret["cfg"] = cfg' or "NoneType" not in str(e):
                                raise
                            ret=None
                        if ret is not None:pose=ret["cam_from_world"]
                        group="all"
                    else:
                        group=u["split"];ids=[dbids[n] for n in u["names"] if n in dbids]
                        extra["registered_references"]=len(ids)
                        if ids:
                            ret,log=localize_sfm.pose_from_cluster(localizer,q,cameras[q],ids,fp,mp)
                            extra.update(scene_correspondences=len(log["points3D_ids"]),image_matches=int(log["num_matches"]))
                            if ret is not None:pose=ret["cam_from_world"]
                            else:pose=reconstruction.images[ids[0]].cam_from_world()
                        else:ret=None
                    row=dict(ordinal=i,query=q,group=group,retrieved=len(u["names"]),solver_success=ret is not None,
                             inliers=int(ret["num_inliers"]) if ret is not None else 0,
                             pose_source="PNP" if ret is not None else ("RETRIEVAL_FALLBACK" if pose is not None else "NO_POSE"),
                             pose_qwxyz_txyz=None if pose is None else np.r_[pose.rotation.quat[[3,0,1,2]],pose.translation].tolist(),
                             infer_hash=bridge["infer_hash"],**extra)
                    dump(marker,row)
                row=read_json(marker)
                if row["query"]!=q or row["infer_hash"]!=bridge["infer_hash"]:raise ValueError("wrong query or checkpoint")
                result.append(row)
                if (i+1)%5==0 or i+1==len(units):
                    dump(out/(domain+"_pose_progress.json"),dict(done=i+1,total=len(units),pnp=sum(v["solver_success"] for v in result)))
        with (out/(domain+"_poses.txt")).open("w") as f:
            for row in result:
                if row["pose_qwxyz_txyz"] is not None:f.write(Path(row["query"]).name+" "+" ".join(format(x,".16g") for x in row["pose_qwxyz_txyz"])+"\n")
        table(out/(domain+"_localization_queries.csv"),result,["ordinal","query","group","retrieved","solver_success","inliers","pose_source"])
        def cohort(rows):
            return dict(queries=len(rows),pnp=sum(v["solver_success"] for v in rows),fallback=sum(v["pose_source"]=="RETRIEVAL_FALLBACK" for v in rows),
                        no_pose=sum(v["pose_source"]=="NO_POSE" for v in rows))
        stats=cohort(result)
        stats.update(dataset=domain,status="LOCAL_POSES_COMPLETE",map=map_stats,topk=len(units[0]["names"]),by_group=
                     {g:cohort([v for v in result if v["group"]==g]) for g in {v["group"] for v in result}},
                     evaluation="local PnP coverage; online accuracy requires withheld query ground truth",
                     benchmark_threshold_recall_pct=None,external_submission=False)
        dump(out/(domain+"_localization_metrics.json"),stats)
        print(json.dumps(stats,ensure_ascii=False),flush=True)

if __name__=="__main__":
    main()
