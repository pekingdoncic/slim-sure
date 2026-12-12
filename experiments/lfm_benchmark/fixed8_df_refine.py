"""Run and audit both released DF-SfM multiview refinement iterations for one coarse model."""
import argparse
from itertools import combinations
import importlib
import os
from pathlib import Path
import sys
import tempfile
import time
from server_guard import require_server
require_server()
from common import BASE,dump,inside,read_json,rundir,safe_name,sha
from eval_pipelines.fixed8_refine_runtime import configure

def initial_record(coarse, inp, strict, settings_file):
    return dict(dataset=coarse["dataset"], scene=inp["scene"], bag=inp["bag"],
                infer_hash=coarse["infer_hash"], unit_digest=coarse["unit_digest"],
                weight_sha256=strict["weight_sha256"], images=len(inp["images"]), bridge="DF_UNIFIED",
                img_preload=(coarse["dataset"]=="eth"), dataloader_workers=0,
                coarse_model=coarse.get("model"), settings=str(settings_file), rounds=[])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run-id",type=safe_name,required=True)
    p.add_argument("--empty-only",action="store_true",help="Handle a validated empty coarse result on CPU")
    p.add_argument("--unit",type=Path,required=True);arg=p.parse_args()
    out=rundir(arg.run_id);work=inside(BASE/"work"/arg.run_id)
    folder=inside(arg.unit)
    if not folder.is_relative_to(work/"df_geometry"):raise PermissionError("invalid DF-SfM unit")
    coarse=read_json(folder/"coarse_result.json"); inp=read_json(folder/"df_input.json")
    req=read_json(out/"request.json"); strict=read_json(out/"df_refiner_strict_loading.json")
    receipt=read_json(out/"df_uploaded_weight.json")
    source=Path(receipt["tensor_only_copy"]);cfg=Path(strict["effective_config"])
    if not req["formal_test_requested_by_user"] or coarse["dataset"] not in ("tp","eth") or coarse["infer_hash"]!=inp["infer_hash"]:
        raise PermissionError("invalid model, task or coarse linkage")
    if sha(receipt["actual_file"])!=strict["weight_sha256"] or sha(source)!=strict["prepared_state_sha256"] or sha(cfg)!=strict["effective_config_sha256"] or not strict["all_equal"]:
        raise ValueError("refinement resource digest differs from the strict model-load outcome")
    saved=folder/"refined_models.json"
    if saved.exists():return
    import yaml
    domain=coarse["dataset"]
    tpl="eth3d_tri" if domain=="eth" else "texturepoor_sfm"
    settings_file=BASE/"work/benchmark_assets/software/pinned/dfsfm/hydra_configs"/tpl/"dfsfm.yaml"
    settings=yaml.safe_load(settings_file.read_text())
    nc=settings["neuralsfm"];cc=settings["colmap_cfg"];cc["n_threads"]=4
    assert nc["refine_iter_n_times"]==2 and bool(nc.get("tri_refine_pose_and_points",False)) is False
    result=initial_record(coarse,inp,strict,settings_file)
    if not coarse.get("model") or coarse["points3D"]==0:
        result.update(outcome="NO_COARSE_MODEL",models=[],refinement_updates=0)
        dump(saved,result)
        print(result,flush=True)
        return
    if arg.empty_only:
        return
    images=inp["images"]
    attempts=result["rounds"]
    preload_images=result["img_preload"]
    os.environ["CUDA_VISIBLE_DEVICES"]=req["shared_gpu_exception"]["device"]
    os.environ["PATH"]=str(work/"geometry_bin")+os.pathsep+os.environ["PATH"]
    os.environ["COLMAP_PATH"]=str(work/"geometry_bin/colmap")
    torch_cache=work/"runtime"/"refine_cache";torch_cache.mkdir(exist_ok=True,parents=True)
    for key in ("TORCH_HOME","XDG_CACHE_HOME","MPLCONFIGDIR"):os.environ[key]=str(torch_cache)
    configure(work)
    import torch
    from adapters.fixed8_formal import guard_gpu
    guard_gpu(req)
    policy=req["shared_gpu_exception"]
    free,total=torch.cuda.mem_get_info();cap=min(policy["max_allocator_gib"]*2**30,free-policy["reserved_free_gib"]*2**30)
    if cap<6*2**30:raise RuntimeError("not enough headroom")
    torch.cuda.set_per_process_memory_fraction(cap/total)
    torch.set_num_threads(1)
    post=importlib.import_module("src.post_optimization.post_optimization")
    # The official loader exchanges tensors over AF_UNIX. Long per-run temp paths exceed its socket limit.
    worker=importlib.import_module("src.post_optimization.matcher_model.multiview_match_worker")
    original_loader=worker.DataLoader
    def in_process_loader(*args,**kwargs):
        kwargs["num_workers"]=0
        return original_loader(*args,**kwargs)
    worker.DataLoader=in_process_loader
    from src.MultiviewMatcher.MultiviewMatcher import MultiviewMatcher
    original_match=post.multiview_matcher;original_forward=MultiviewMatcher.forward
    original_geometry=post.sfm_model_geometry_refiner.main
    def match(*a,**k):
        guard_gpu(req)
        attempts.append(dict(iteration=len(attempts)+1,neural_forwards=0,geometry_success=None))
        start=time.monotonic();result=original_match(*a,**k)
        attempts[-1]["neural_seconds"]=time.monotonic()-start
        return result
    def forward(self,*a,**k):
        result=original_forward(self,*a,**k);attempts[-1]["neural_forwards"]+=1
        return result
    def geometry(*a,**k):
        start=time.monotonic();ok=original_geometry(*a,**k)
        attempts[-1].update(geometry_success=bool(ok),geometry_seconds=time.monotonic()-start)
        return ok
    post.multiview_matcher=match;MultiviewMatcher.forward=forward;post.sfm_model_geometry_refiner.main=geometry
    attempt=Path(tempfile.mkdtemp(prefix="refined-",dir=folder));(attempt/"input").mkdir()
    match_file=attempt/"input"/"matches.h5";match_file.symlink_to(folder/"matches.h5")
    final=attempt/"colmap_refined";pairs=[" ".join(pair) for pair in combinations(images,2)]
    post.post_optimization(images,pairs,coarse["model"],str(final),str(match_file),
        chunk_size=nc["NEUSFM_refinement_chunk_size"],matcher_model_path=[str(source)],matcher_cfg_path=[str(cfg)],
        img_resize=nc["img_resize"],img_preload=preload_images,fine_match_use_ray=False,colmap_configs=cc,
        only_basename_in_colmap=True,refine_iter_n_times=2,refine_3D_pts_only=domain=="eth",verbose=False)
    models=[attempt/"model_refined_0",final]
    if len(attempts)!=2 or any(not (m/"images.bin").exists() for m in models):
        raise RuntimeError("official two-round path did not yield two readable models")
    result.update(outcome="TWO_ROUNDS" if all(s["geometry_success"] and s["neural_forwards"] for s in attempts) else "AUTHOR_FALLBACK",
                  models=list(map(str,models)),refinement_updates=sum(bool(s["geometry_success"] and s["neural_forwards"]) for s in attempts),
                  gpu_peak_gib=torch.cuda.max_memory_reserved()/2**30)
    dump(saved,result);print(result,flush=True)

if __name__=="__main__":main()
