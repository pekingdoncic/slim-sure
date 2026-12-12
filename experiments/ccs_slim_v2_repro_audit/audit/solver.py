"""Single-thread OpenCV per worker; every paired call uses the repository's native solver."""
import hashlib
import math
import multiprocessing as mp
import os
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from utils.metrics import estimate_pose, relative_pose_error
from .common import CACHE, ROOT, digest, read, sha, write

REFERENCE = 66


def solve(meta, p, q, seed):
    cv2.setRNGSeed(int(seed))
    k0, k1, gt = (np.asarray(meta[k], np.float64) for k in ("K0","K1","T_0to1"))
    try:
        result = estimate_pose(p, q, k0, k1, 0.5, 0.99999)
    except cv2.error:
        result = None
    if result is None:
        return None
    t, r = relative_pose_error(gt, *result[:2])
    return [float(r),float(t)] if np.isfinite([r,t]).all() else None


def error(angles):
    return max(angles) if angles is not None else None


def equal(a, b, atol=1e-7):
    if a is None or b is None:
        return a is None and b is None
    return bool(np.allclose(a,b,atol=atol,rtol=0))


def shuffle_indices(domain, key, seed, n):
    # Exclude model and solver seed from the permutation stream for paired comparisons.
    entropy = int(digest(["correspondence-order-v1",domain,*key,seed])[:32],16)
    return np.random.default_rng(entropy).permutation(n)


def worker(job):
    pair, mode, seeds, identity = job
    key = digest([identity,pair.checksum,pair.key,pair.meta,mode,seeds])
    f = CACHE/"solver"/mode/key[:2]/(key+".json")
    if f.exists():
        v = read(f)
        if v.get("identity") == key and v.get("sha256") == digest(v["values"]):
            return pair.key, v["values"]
    p,q,_ = pair.arrays()
    raw = {}
    for seed in seeds:
        if mode == "original":
            raw[str(seed)] = solve(pair.meta,p,q,seed)
        else:
            order = shuffle_indices(pair.domain, pair.key, seed, len(p))
            raw[str(seed)] = solve(pair.meta,p[order],q[order],REFERENCE)
    if mode == "original":
        baseline = [pair.row["rotation_error"],pair.row["translation_error"]] if pair.row["solver_status"]=="ok" else None
        if not equal(raw[str(REFERENCE)],baseline):
            raise ValueError(f"Seed 66 native replay differs from saved pose for {pair.model}/{pair.uid}: {raw[str(REFERENCE)]}, {baseline}")
    write(f, {"identity":key,"values":raw,"sha256":digest(raw)})
    return pair.key, raw


class Solver:
    def __init__(self, seeds):
        self.seeds = list(seeds)
        self.workers = max(1,min(16,len(os.sched_getaffinity(0))))
        self.default_threads = cv2.getNumThreads()
        self.identity = digest([sha(__file__),sha(ROOT/"utils/metrics.py"),cv2.__version__,
                cv2.getBuildInformation(),np.__version__,1])
        self.measured = {}

    def series(self, pairs, mode):
        sample = next(iter(pairs.values()))
        key = sample.model,sample.config,sample.domain,mode
        if key in self.measured:
            return self.measured[key]
        seeds = list(dict.fromkeys([*self.seeds,REFERENCE])) if mode=="original" else self.seeds
        jobs = [(pair,mode,seeds,self.identity) for pair in pairs.values()]
        label = f"{sample.model} {sample.config} {sample.domain} {mode}"
        # Fork CPU-only native imports before any CUDA initialization in this process.
        with mp.get_context("fork").Pool(self.workers,initializer=cv2.setNumThreads,initargs=(1,)) as pool:
            measured = dict(tqdm(pool.imap_unordered(worker,jobs,chunksize=1),total=len(jobs),desc=label,mininterval=3))
        if set(measured) != set(pairs):
            raise ValueError("Incomplete paired solver experiment")
        self.measured[key] = measured
        return measured


def errors_at(series, seed):
    return {key:error(seeds[str(seed)]) for key,seeds in series.items()}
