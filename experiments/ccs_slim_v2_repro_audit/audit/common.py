"""Validated, read-only inputs and metrics for the development cohorts."""
import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from experiments.ccs_slim_v2_diag.diag.protocol import (
    read, write, digest, sha, csvfile, atomic, cohort, pair_key, load_cohorts,
)
from experiments.lowtex_pro5000_hr_aug.evaluation.pose import auc

HOME_DIR = Path(__file__).resolve().parents[1]
ROOT = HOME_DIR.parents[1]
CACHE = HOME_DIR / "cache"
RUN = "20261202T142647713575Z_523e631f"
V2 = "v2_medium_01"
V1 = "medium_adapt_20261128T144231Z"
ON = "k16_t0.1_nall_r1"
OFF = "k16_t0.1_nall_r0"
SIX = "k6_t0.1_nall_r1"
DEPLOY = "k6_t0.2_nall_r1"
TP = ("1012", "1026", "1029")


@dataclass(frozen=True)
class Pair:
    model: str
    config: str
    domain: str
    scene: str
    uid: str
    path: Path
    checksum: str
    meta: dict
    row: dict

    @property
    def key(self):
        return self.scene, self.uid

    def arrays(self):
        with np.load(self.path, allow_pickle=False) as src:
            p, q, score = (src[k] for k in ("p", "q", "score"))
        n = self.row["n_matches"]
        if p.shape != (n, 2) or q.shape != p.shape or score.shape != (n,):
            raise ValueError(f"Invalid solver input shape for {self.uid}")
        if not all(np.isfinite(x).all() for x in (p, q, score)):
            raise ValueError(f"Nonfinite solver input for {self.uid}")
        return p, q, score


class Inputs:
    def __init__(self, args):
        self.diag = args.diag_run_dir.resolve(strict=True)
        self.v2 = args.v2_run_dir.resolve(strict=True)
        self.v1 = args.v1_run_dir.resolve(strict=True)
        self.ident = read(self.diag / "identity.json")
        self.run = read(self.v2 / "run.json")
        self.freeze = read(self.v1 / "model_freeze.json")
        status = read(self.diag / "status.json")
        if (status["mode"] != "full" or status["stage"] != "finished" or status["errors"] or
                self.ident["v2"] != self.run["identity"] or self.ident["v1"] != self.freeze["identity"]):
            raise ValueError("Run, cohort or frozen model identity mismatch")
        self.protocol = read(self.diag / "protocol.json")
        if (self.protocol["ransac_px"], self.protocol["ransac_conf"], self.protocol["seed"]) != (0.5, 0.99999, 66):
            raise ValueError("Unexpected frozen solver protocol")
        if sha(ROOT/"utils/metrics.py") != self.ident["solver_sha"]:
            raise ValueError("Native pose solver differs from the stored run")
        for rel in ("experiments/ccs_slim_v2_diag/diag/native.py",
                    "experiments/lowtex_pro5000_hr_aug/evaluation/pose.py",
                    "experiments/lowtex_pro5000_hr_aug/evaluation/eval_hr.py"):
            if sha(ROOT/rel) != read(self.diag/"source_hashes.json")[rel]:
                raise ValueError(f"Input implementation differs: {rel}")
        self.rows, manifests = load_cohorts(ROOT, "full")
        if manifests != self.ident["manifest_sha"]:
            raise ValueError("Frozen development manifest SHA mismatch")
        expected = read(self.diag/"cohort.json")
        self.order = {}
        for domain in ("tp", "md"):
            self.order[domain] = [pair_key(x) for x in cohort(expected[domain], domain, "full")]
            if self.order[domain] != list(map(pair_key, self.rows[domain])):
                raise ValueError("Development pair order mismatch")
        self.baseline = read(self.diag/"baseline_reproduction.json")
        self.sets = {}

    def pairs(self, model, config, domain):
        tag = model, config, domain
        if tag in self.sets:
            return self.sets[tag]
        conf = {"k":int(config.split("_")[0][1:]), "thr":float(config.split("_")[1][1:]),
                "top_n":None, "residual":int(config[-1]), "key":config}
        ident = digest([self.ident["identity"], model, conf])
        folder = self.diag/"pairs"/model/config/domain
        records = {}
        for scene, uid in self.order[domain]:
            f = folder/(digest([scene,uid])+".json")
            rec = read(f)
            x = rec["payload"]
            if (rec["identity"] != ident or rec["digest"] != digest(x) or
                    (x["row"]["scene_id"], x["row"]["pair_id"]) != (scene, uid) or
                    (x["meta"]["scene"], x["meta"]["pair_id"]) != (scene, uid)):
                raise ValueError(f"Pair receipt identity mismatch: {f}")
            blob = f.with_suffix(".npz")
            if x.get("blob") is None or sha(blob) != x["blob"]:
                raise ValueError(f"Missing or invalid match export: {blob}")
            records[scene,uid] = Pair(model, config, domain, scene, uid, blob, x["blob"], x["meta"], x["row"])
        self.sets[tag] = records
        return records


def grouped_auc(errors):
    groups = defaultdict(list)
    for (scene, uid), val in errors.items():
        groups[scene].append(val)
    out = {s: auc(values,(10,))["auc@10"] for s,values in sorted(groups.items())}
    return {"overall": float(np.mean(list(out.values()))), **out}


def contributions(errors):
    """Allocate each recall increment's trapezoid to its pair, split ties symmetrically."""
    grouped = defaultdict(list)
    for key, e in errors.items():
        grouped[key[0]].append((key,e))
    out = dict.fromkeys(errors, 0.0)
    for rows in grouped.values():
        finite = defaultdict(list)
        for key, e in rows:
            if e is not None and e < 10:
                finite[float(e)].append(key)
        prev = 0.0
        weight = 100.0 / (len(grouped)*len(rows)*10.0)
        for err, keys in sorted(finite.items()):
            value = weight * ((10.0-err)+(err-prev)/(2*len(keys)))
            for key in keys:
                out[key] = value
            prev = err
    if not math.isclose(sum(out.values()), grouped_auc(errors)["overall"], abs_tol=1e-9):
        raise AssertionError("Trapezoid attribution does not conserve macro AUC")
    return out


def stats(values):
    x = np.asarray(values, dtype=float)
    if x.min() == x.max():
        value = float(x[0])
        return dict(mean=value, std=0.0, minimum=value, maximum=value, span=0.0)
    return dict(mean=float(x.mean()), std=float(x.std(ddof=1)) if len(x)>1 else 0.0,
                minimum=float(x.min()), maximum=float(x.max()), span=float(np.ptp(x)))


def git_outside():
    import subprocess
    return subprocess.check_output(["git","--no-optional-locks","status","--short","--untracked-files=all",
        "--",".",":(exclude)experiments/ccs_slim_v2_repro_audit"], cwd=ROOT,text=True)
