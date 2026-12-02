import argparse
import os
from pathlib import Path
from ..common import BUDGET, baseline, models, relative_to_root, repo_root, safe_run_id


def options(argv=None):
    p=argparse.ArgumentParser(description="CCS-SLiM v2 independent training and paired development evaluation")
    p.add_argument("--mode",choices=BUDGET,default="smoke")
    p.add_argument("--models",default="p3_v2,p4_v2",help="comma-separated model names, or all")
    p.add_argument("--gpu",default=os.getenv("CUDA_VISIBLE_DEVICES","0"))
    p.add_argument("--vram-cap-gib",type=float,default=44.)
    p.add_argument("--repo-root",default=os.getenv("SLIM_REPO_ROOT"))
    for key,env in (("data-root","MEGADEPTH_ROOT"),("texturepoor-root","TEXTUREPOOR_ROOT"),
                    ("scannet-root","SCANNET_ROOT"),("scannet-index-root","SCANNET_INDEX_ROOT"),
                    ("weights","SLIM_WEIGHTS"),("baseline-report","SLIM_BASELINE_REPORT")):
        p.add_argument("--"+key,default=os.getenv(env))
    p.add_argument("--python",default=os.getenv("SLIM_PYTHON",os.getenv("PYTHON","python")))
    p.add_argument("--router-topk",type=int,choices=(8,16,24),default=16)
    p.add_argument("--lhg-max-delta",type=float,choices=(1.5,2.),default=2.)
    p.add_argument("--log-every",type=int,default=10)
    p.add_argument("--run-id",type=safe_run_id)
    for name in ("resume-pipeline","eval-sealed-test","dry-run"):
        p.add_argument("--"+name,action="store_true")
    p.add_argument("--print-run-id",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args(argv)
    requested=a.models
    a.models=models(requested)
    if requested.lower()!="all" and {"p1","p2"}.intersection(a.models):
        p.error("use --models all to explicitly retrain the historical P1/P2 controls")
    if not 0<a.vram_cap_gib<=44 or a.log_every<1:
        p.error("process cap must be in (0,44] GiB and log frequency must be positive")
    a.repo_root=repo_root(a.repo_root)
    root=a.repo_root
    tp=next((d for d in ("data/TexturePoorSfM_dataset","data/Texture-PoorSfMDataset")
             if (root/d).is_dir()),"data/TexturePoorSfM_dataset")
    for key,default in (("weights","ckpt/megadepth_19epochs.ckpt"),("data_root","data/megadepth"),
                        ("texturepoor_root",tp),("scannet_root","data/scannet")):
        setattr(a,key,relative_to_root(getattr(a,key) or default,root))
    a.scannet_index_root=relative_to_root(a.scannet_index_root or "assets/scannet_test_1500",root)
    a.baseline_report=baseline(root,a.baseline_report)
    return a
