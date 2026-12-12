import argparse
import math
import os
from pathlib import Path

from experiments.ccs_slim_v2.common import BUDGET, config, repo_root, safe_run_id

EXP = Path(__file__).resolve().parents[1]
GROUPS = ("fixed8", "adaptive", "adaptive_texdrop", "fixed8_texdrop")
HISTORY = ("medium_adapt_20261128T144231Z", "v2_medium_01", "20261202T142647713575Z_523e631f")


def options(argv=None):
    p = argparse.ArgumentParser(description="CCS-SLiM v3 progressive training and clean development evaluation")
    p.add_argument("--mode", choices=BUDGET, default="smoke")
    p.add_argument("--models", help="comma-separated group names; explicit for medium/full")
    p.add_argument("--gpu", default=os.getenv("CUDA_VISIBLE_DEVICES", "0"))
    p.add_argument("--vram-cap-gib", type=float, default=44.)
    p.add_argument("--k-low", type=int, default=6)
    p.add_argument("--k-high", type=int, default=12)
    p.add_argument("--high-entropy-ratio", type=float, default=.35)
    p.add_argument("--route-temperature", type=float, help="absolute cosine-logit temperature; native CCFI default")
    p.add_argument("--lhg-max-delta", type=float, default=2.)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--tqdm-refresh", type=float, default=.5)
    p.add_argument("--run-id", type=safe_run_id)
    p.add_argument("--resume-pipeline", action="store_true")
    p.add_argument("--skip-baseline-reval", action="store_true", help="use only complete identity-matched baseline receipts; record missing baselines")
    p.add_argument("--texdrop", action="store_true")
    p.add_argument("--eval-sealed-test", action="store_true")
    p.add_argument("--check-config", action="store_true", help="resolve configuration and budgets without loading data or CUDA")
    for name, env in (("repo-root","SLIM_REPO_ROOT"),("data-root","MEGADEPTH_ROOT"),("texturepoor-root","TEXTUREPOOR_ROOT"),
                      ("weights","SLIM_WEIGHTS"),("v1-report","SLIM_V1_REPORT"),("v2-report","SLIM_V2_REPORT"),
                      ("diag-run-dir","SLIM_DIAG_RUN_DIR"),("python","SLIM_PYTHON")):
        p.add_argument("--"+name, default=os.getenv(env))
    a = p.parse_args(argv)
    if a.mode in ("medium","full") and not a.models:
        p.error("Medium/Full require explicit --models")
    a.models = (a.models or ",".join(GROUPS[:3])).split(",")
    if not a.models or set(a.models)-set(GROUPS) or len(set(a.models)) != len(a.models):
        p.error("unknown or repeated model group")
    if a.texdrop and (len(a.models) != 1 or not a.models[0].endswith("_texdrop")):
        p.error("--texdrop may only confirm a single C or D group")
    if a.eval_sealed_test:
        p.error("this training entry supports development only; sealed submission requires a separately authorized frozen identity")
    if not (0 < a.vram_cap_gib <= 44 and 1 <= a.k_low <= a.k_high and 0 <= a.high_entropy_ratio <= 1
            and math.isfinite(a.lhg_max_delta) and a.lhg_max_delta > 0 and a.log_every >= 1 and a.tqdm_refresh > 0
            and (a.route_temperature is None or math.isfinite(a.route_temperature) and a.route_temperature > 0)):
        p.error("invalid budget, temperature, graph bound or reporting cadence")
    root = repo_root(a.repo_root)
    a.repo_root = root
    exp = root/"experiments"
    for key, default in (("data_root",root/"data/megadepth"),("texturepoor_root",root/"data/TexturePoorSfM_dataset"),
                         ("weights",root/"ckpt/megadepth_19epochs.ckpt"),("v1_report",exp/"lowtex_pro5000_hr_aug/reports/medium"/HISTORY[0]),
                         ("v2_report",exp/"ccs_slim_v2/reports/medium"/HISTORY[1]),("diag_run_dir",exp/"ccs_slim_v2_diag/reports/full"/HISTORY[2])):
        setattr(a,key,(root / (getattr(a,key) or default)).resolve())
    return a


def model_config(a, name, policy=None, fixed=None, seed=0):
    c = config("p4_v2")
    k = fixed if fixed is not None else 8 if name.startswith("fixed8") else None
    c.update(model=name, k_low=k if k is not None else a.k_low, k_high=k if k is not None else a.k_high,
             high_entropy_ratio=a.high_entropy_ratio, route_policy=policy or ("fixed" if k is not None else "adaptive"),
             route_seed=seed, route_temperature=a.route_temperature, lhg_max_delta=a.lhg_max_delta,
             texdrop=name.endswith("_texdrop"), router_topk=k if k is not None else a.k_high)
    return c
