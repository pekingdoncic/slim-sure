"""Invoke pinned DF-SfM coarse_SfM_runner and its official evaluator in its Python 3.9 environment."""
import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import sys
import tempfile
import types

import numpy as np
from PIL import Image  # Load PIL.Image used by the released generate_empty script.
import yaml
from server_guard import require_server

ROOT = require_server()
BASE = ROOT/"experiments/lfm_benchmark"
SOFTWARE = BASE/"work/benchmark_assets/software"
DF = SOFTWARE/"pinned/dfsfm"

def namespace(name, location):
    module = types.ModuleType(name)
    module.__path__ = [str(location)]
    sys.modules[name] = module

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("marker", type=Path)
    parser.add_argument("run")
    args = parser.parse_args()
    work = (BASE/"work"/args.run).resolve(strict=True)
    out = (BASE/"results"/args.run).resolve(strict=True)
    if work.parent != BASE/"work" or out.parent != BASE/"results":
        raise ValueError("invalid run path")
    marker = args.marker.resolve(strict=True)
    if not marker.is_relative_to(work/"df_geometry") or marker.name != "df_input.json":
        raise ValueError("unregistered geometry input")
    info = json.loads(marker.read_text())
    domain = info["dataset"]
    spec = json.loads((out/"request.json").read_text())
    if domain not in ("tp","eth") or domain not in spec["datasets"] or not spec["formal_test_requested_by_user"]:
        raise PermissionError("missing geometry registration")
    directory = marker.parent
    attempt = Path(tempfile.mkdtemp(prefix="coarse-",dir=directory))
    namespace("src",DF/"src")
    namespace("third_party",DF/"third_party")
    namespace("third_party.Hierarchical_Localization",SOFTWARE/"pinned/df_Hierarchical_Localization")
    sys.path.insert(1, str(DF))
    from src.sfm_runner.coarse_sfm_runner import coarse_SfM_runner
    from src.evaluator.evaluator import Evaluator
    from src.utils.colmap.read_write_model import read_model, qvec2rotmat
    import pycolmap
    assert pycolmap.__version__ == "0.3.0"
    cfg = yaml.safe_load((DF/"hydra_configs"/("eth3d_tri" if domain=="eth" else "texturepoor_sfm")/"dfsfm.yaml").read_text())["colmap_cfg"]
    cfg["n_threads"] = 4
    images = info["images"]
    pairs = [" ".join(x) for x in combinations(images,2)]
    if len(pairs) != info["directed_pairs"] or not all(Path(n).is_file() for n in images):
        raise ValueError("geometry unit is incomplete")
    source = ROOT/"data"/("TexturePoorSfM_dataset" if domain=="tp" else "eth3d")/info["scene"]
    if domain == "tp":
        poses = source/info["bag"]/"poses"
        intrinsics = source/info["bag"]/"intrins"
    else:
        reference = source/"dslr_calibration_undistorted"
        cams, imgs, _ = read_model(str(reference), ext=".txt")
        byname = {Path(im.name).name:im for im in imgs.values()}
        poses,intrinsics = attempt/"poses",attempt/"intrins"
        poses.mkdir(); intrinsics.mkdir()
        for path in images:
            path = Path(path)
            im = byname[path.name]; cam = cams[im.camera_id]
            if cam.model == "PINHOLE":
                fx,fy,cx,cy = cam.params
            elif cam.model == "SIMPLE_RADIAL":
                fx,cx,cy,_ = cam.params
                fy = fx
            else:
                raise ValueError(f"unexpected ETH3D camera {cam.model}")
            T = np.eye(4); T[:3,:3] = qvec2rotmat(im.qvec); T[:3,3] = im.tvec
            np.savetxt(poses/(path.stem+".txt"),T)
            np.savetxt(intrinsics/(path.stem+".txt"),np.array([[fx,0,cx],[0,fy,cy],[0,0,1]]))
    envbin = work/"geometry_bin"
    os.environ["PATH"] = str(envbin)+os.pathsep+os.environ["PATH"]
    os.environ["COLMAP_PATH"] = str(envbin/"colmap")
    coarse = attempt/"colmap_coarse"
    coarse_SfM_runner(images.copy(),pairs,str(attempt),str(directory/"keypoints.h5"),
                      str(directory/"matches.h5"),str(coarse),colmap_configs=cfg,
                      triangulation_mode=domain=="eth",prior_intrin_path=str(intrinsics),
                      prior_pose_path=str(poses) if domain=="eth" else None,verbose=False)
    models = [(pycolmap.Reconstruction(str(p.parent)),p.parent) for p in sorted(coarse.glob("*/images.bin"))]
    result = {k:info[k] for k in ("dataset","scene","bag","stage","stride","infer_hash","unit_digest","directed_pairs","valid_native","deduplicated_grid_matches")}
    result.update(images=len(images),stage="coarse",bridge="DF_UNIFIED",models=len(models),
                  registered=0,points3D=0,refinement_rounds=0)
    evaluator = Evaluator(images,str(poses),triangulate_mode=domain=="eth")
    if models:
        model,path = max(models,key=lambda m:m[0].num_reg_images())
        result.update(model=str(path),registered=model.num_reg_images(),points3D=model.num_points3D())
    else:
        path = None
    if domain == "eth":
        if path is None:
            raise RuntimeError("known-pose triangulation produced no readable model")
        evaluator.gt_scan_path = str(BASE/"work/benchmark_assets/eth3d_eval/scenes"/info["scene"]/"dslr_scan_eval/scan_alignment.mlp")
        evaluator.multiview_eval_tool_path = str(envbin/"ETH3DMultiViewEvaluation")
        if not Path(evaluator.gt_scan_path).is_file():
            raise FileNotFoundError(evaluator.gt_scan_path)
        _,metrics = evaluator.eval_metric(str(path))
        result["metrics"] = metrics
    else:
        # The official evaluator assigns a failed bag zero AUC, and unregistered pairs infinite error.
        _,metrics = evaluator.eval_metric(str(path) if path else None)
        result["metrics"] = metrics
    result["outcome"] = "RECONSTRUCTED" if path and result["points3D"] else "NO_SPARSE_MODEL"
    tmp = directory/"coarse_result.writing"
    tmp.write_text(json.dumps(result,allow_nan=False,indent=2)+"\n")
    tmp.replace(directory/"coarse_result.json")
    print(json.dumps(result,allow_nan=False),flush=True)

if __name__ == "__main__":
    main()
