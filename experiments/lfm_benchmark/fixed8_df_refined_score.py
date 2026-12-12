"""Evaluate coarse and refined DF-SfM outputs in separate, checkpoint-bound records."""
import argparse
from pathlib import Path
import json
import os
import sys
from server_guard import require_server
ROOT=require_server();BASE=ROOT/"experiments/lfm_benchmark"
from fixed8_df_backend import namespace

def main():
    arg=argparse.ArgumentParser(description=__doc__);arg.add_argument("work",type=Path);arg.add_argument("unit",type=Path);opt=arg.parse_args()
    work=opt.work.resolve(strict=True);folder=opt.unit.resolve(strict=True)
    if work.parent!=BASE/"work" or not folder.is_relative_to(work/"df_geometry"):raise PermissionError("invalid model path")
    inf=json.loads((folder/"df_input.json").read_text());coarse=json.loads((folder/"coarse_result.json").read_text())
    refined=json.loads((folder/"refined_models.json").read_text())
    assert coarse["infer_hash"]==refined["infer_hash"]==inf["infer_hash"]
    sw=BASE/"work/benchmark_assets/software";df=sw/"pinned/dfsfm"
    namespace("src",df/"src");namespace("third_party",df/"third_party");namespace("third_party.Hierarchical_Localization",sw/"pinned/df_Hierarchical_Localization")
    import pycolmap
    from src.evaluator.evaluator import Evaluator
    domain=refined["dataset"];outputs=[]
    poses=(ROOT/"data/TexturePoorSfM_dataset"/inf["scene"]/inf["bag"]/"poses" if domain=="tp" else Path(coarse["model"]).parent.parent/"poses")
    for i in range(2):
        metrics=None;nreg=npts=0
        if refined["models"]:
            model=Path(refined["models"][i]).resolve(strict=True)
            if not model.is_relative_to(folder):raise PermissionError("unexpected refined model")
            rec=pycolmap.Reconstruction(str(model));nreg=rec.num_reg_images();npts=rec.num_points3D()
            evaluator=Evaluator(inf["images"],str(poses),triangulate_mode=domain=="eth")
            if domain=="eth":
                evaluator.gt_scan_path=str(BASE/"work/benchmark_assets/eth3d_eval/scenes"/inf["scene"]/"dslr_scan_eval/scan_alignment.mlp")
                evaluator.multiview_eval_tool_path=str(work/"geometry_bin/ETH3DMultiViewEvaluation")
            _,metrics=evaluator.eval_metric(str(model))
        elif domain=="tp":
            evaluator=Evaluator(inf["images"],str(poses),triangulate_mode=False)
            _,metrics=evaluator.eval_metric(None)
        row={k:coarse[k] for k in ("dataset","scene","bag","infer_hash","unit_digest","directed_pairs","images")}
        row.update(stage="refined_"+str(i+1),bridge="DF_UNIFIED",weight_sha256=refined["weight_sha256"],registered=nreg,points3D=npts,
                   metrics=metrics,outcome="RECONSTRUCTED" if npts else "NO_SPARSE_MODEL",pipeline_outcome=refined["outcome"],
                   round_execution=refined["rounds"][i] if refined["rounds"] else None,
                   model=refined["models"][i] if refined["models"] else None)
        outputs.append(row)
    target=folder/"refined_result.json";tmp=target.with_suffix(".writing")
    tmp.write_text(json.dumps(outputs,allow_nan=False,indent=2)+"\n");tmp.replace(target)
    print(domain,inf["scene"],inf["bag"],[(v["registered"],v["points3D"]) for v in outputs])
if __name__=="__main__":main()
