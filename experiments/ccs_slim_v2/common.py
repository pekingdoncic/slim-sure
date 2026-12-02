"""Portable paths, immutable inputs and run receipts."""
import os
import re
import subprocess
from pathlib import Path

from experiments.lowtex_pro5000_hr_aug.utils.run_io import (
    append, atomic_path, config as old_config, digest, lock, now, read, sha, write,
)

EXP = Path(__file__).resolve().parent
OLD = EXP.parent / "lowtex_pro5000_hr_aug"
HISTORY = "medium_adapt_20261128T144231Z"
PKG = "experiments.ccs_slim_v2"
BUDGET = dict(smoke=(10, 10), short=(1000, 1000), medium=(5000, 3000), full=(10000, 6000))
NATIVE = dict(p0="P0", p1="P1", p2="P2", p3_v2="P3", p4_v2="P4", p3_route_ctrl="P3")
DEV = ("megadepth", "texturepoor")


def models(value):
    names = list(NATIVE)[:5] if value.lower() == "all" else value.lower().split(",")
    if len(names) != len(set(names)) or not set(names) <= NATIVE.keys():
        raise ValueError("unknown or repeated model")
    return names


def config(name, k=16, c=2.0):
    if k not in (8, 16, 24) or c not in (1.5, 2.):
        raise ValueError("unsupported K or residual limit")
    cfg = old_config(NATIVE[name])
    cfg.update(model=name, refine_iters=4, workers=6, persistent_workers=True, pin_memory=True,
               graph_chunk_size=4096, route_block_chunk=256, micro_batch_candidates=[2, 4, 8, 16])
    if name in ("p3_v2", "p3_route_ctrl", "p4_v2"):
        cfg.update(router_topk=k, refine_iters=2, lhg_max_delta=c,
                   route_loss_weight=0.1 if name == "p3_route_ctrl" else 0.4, rank_loss_weight=0.05)
    return cfg


def repo_root(cli=None):
    return Path(cli or os.getenv("SLIM_REPO_ROOT") or subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=EXP, text=True).strip()).resolve()


def relative_to_root(value, root):
    path = Path(value).expanduser()
    return (root / path).resolve()


def baseline(root, override=None):
    if override:
        p = relative_to_root(override, root)
        if p.is_file() and p.name not in ("progress.json", "model_freeze.json"):
            return p
        return p.parent if p.is_file() else p
    return root / "experiments/lowtex_pro5000_hr_aug/reports/medium" / HISTORY


def verify_protocol():
    entries = {}
    for line in (EXP / "audit/frozen.sha256").read_text().splitlines():
        value, name = line.split()
        if sha(EXP / name) != value:
            raise ValueError(f"frozen protocol changed: {name}")
        entries[name] = value
    return entries


def code_identity(root):
    paths = list((root / "src").rglob("*.py")) + list((root / "configs").rglob("*.py"))
    paths += list((root / "utils").rglob("*.py"))
    for sub in ("data", "evaluation", "models", "losses", "training", "utils", "configs"):
        paths += list((OLD / sub).glob("*.py")) + list((OLD / sub).glob("*.yaml"))
    for sub in (EXP, EXP/"training", EXP/"evaluation", EXP/"models", EXP/"scripts"):
        paths += list(sub.glob("*.py")) + list(sub.glob("*.sh"))
    return digest({str(p.relative_to(root)):sha(p) for p in sorted(set(paths))})


def safe_run_id(value):
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,79}", value):
        raise ValueError("invalid run ID")
    return value


def maybe(path):
    return read(path) if path.is_file() else {}


def artifact_receipt(directory, paths, identity):
    entries = {str(p.relative_to(directory)):sha(p) for p in paths}
    if not entries:
        raise ValueError("empty completion receipt")
    return dict(identity=identity, artifacts=entries)


def intact(directory, receipt, identity):
    files = receipt.get("artifacts", {})
    return bool(files and receipt.get("identity") == identity and
                all((directory / p).is_file() and sha(directory / p) == v for p,v in files.items()))
