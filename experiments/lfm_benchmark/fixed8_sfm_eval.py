"""Consume fixed8 pair caches in the published DF-SfM coarse reconstruction tasks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import os
import subprocess
import sys
import time

from server_guard import require_server
require_server()
import numpy as np
from common import BASE, digest, dump, inside, locked, read_json, rundir, safe_name, table
from eval_pipelines.fixed8_df_inputs import SceneInputs

def summarize(out, domain, units, summaries, *, stage="coarse"):
    if not summaries:
        return
    bar = [1,3,5,10,20] if domain=="tp" else [.01,.02,.05]
    base = dict(dataset=domain, bridge="DF_UNIFIED", stage=stage, units=len(units),
                scored_units=len(summaries), total_registered=sum(v["registered"] for v in summaries),
                total_points3D=sum(v["points3D"] for v in summaries),
                reconstructed_units=sum(v["outcome"]=="RECONSTRUCTED" for v in summaries),
                status=("COMPLETE_" if len(units)==len(summaries) else "PARTIAL_")+stage.upper())
    rows=[]
    for v in summaries:
        row={k:v[k] for k in ("scene","bag","images","directed_pairs","registered","points3D","outcome")}
        if domain=="tp":
            row.update({f"auc@{t}":100*v["metrics"]["aucs"][f"auc@{t}"] for t in bar})
        else:
            for m in ("accuracy","completeness"):
                row.update({f"{m}@{t}":100*v["metrics"][m][f"{m}@{t}"] for t in bar})
        rows.append(row)
    counts = list(rows[0])[7:]
    base["macro_mean_pct"] = {k:float(np.mean([row[k] for row in rows])) for k in counts}
    if domain=="tp":
        by_group={}
        for group in sorted({r["scene"] for r in rows} | {str(r["images"])+"-image" for r in rows}):
            cohort=[r for r in rows if group in (r["scene"],str(r["images"])+"-image")]
            by_group[group]={"bags":len(cohort), **{k:float(np.mean([v[k] for v in cohort])) for k in counts}}
        base[stage+"_by_scene_and_size_pct"]=by_group
    if stage != "coarse":
        base["author_geometry_fallbacks"]=sum(v["pipeline_outcome"]=="AUTHOR_FALLBACK" for v in summaries)
        base["neural_forwards"]=sum((v["round_execution"] or {}).get("neural_forwards",0) for v in summaries)
        base["weight_sha256"]=summaries[0]["weight_sha256"]
    table(out/(domain+"_"+stage+"_units.csv"),rows,["scene","bag","images","directed_pairs","registered","points3D","outcome"])
    dump(out/(domain+"_"+stage+"_metrics.json"),base)

def evaluate_unit(unit, *, index, work, domain, run_id, export_only):
    folder = inside(work / "df_geometry" / domain / unit["scene"] / unit.get("bag", "scene"))
    while not index.ready(unit):
        if export_only:
            return None
        time.sleep(5)
    saved = folder / "coarse_result.json"
    if not saved.exists():
        marker = index.export(unit, folder)
        if export_only:
            print("verified input", marker, flush=True)
            return True
        python = BASE / "work/benchmark_assets/software/df-py39/bin/python"
        log = folder / "coarse_execution.log"
        with log.open("a") as fp:
            call = subprocess.run([str(python), "-u", str(BASE / "fixed8_df_backend.py"), str(marker), run_id],
                                  cwd=folder, env={**os.environ, "CUDA_VISIBLE_DEVICES":"", "OMP_NUM_THREADS":"4",
                                                   "OPENBLAS_NUM_THREADS":"1", "PYTHONNOUSERSITE":"1"},
                                  stdout=fp, stderr=subprocess.STDOUT)
        if call.returncode or not saved.is_file():
            raise RuntimeError(f"{unit['scene']}/{unit.get('bag','scene')} coarse reconstruction failed. See {log}")
    result = read_json(saved)
    if result["infer_hash"] != index.binding["infer_hash"] or result["unit_digest"] != digest(unit):
        raise ValueError("coarse result and frozen inputs disagree")
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, type=safe_name)
    parser.add_argument("--domain", choices=("eth", "tp"), required=True)
    parser.add_argument("--stage", choices=("export-ready", "consume"), default="consume")
    parser.add_argument("--workers", type=int, choices=range(1,5), default=1)
    args = parser.parse_args()
    domain = args.domain
    out = rundir(args.run_id)
    work = inside(BASE / "work" / args.run_id)
    with locked(out / (domain + "_coarse_" + args.stage + ".lock")):
        while not (out / (domain + "_binding.json")).is_file():
            time.sleep(15)
        index = SceneInputs(out, domain)
        units = index.archive["units"]
        evaluate = partial(evaluate_unit, index=index, work=work, domain=domain, run_id=args.run_id,
                           export_only=args.stage=="export-ready")
        if args.stage=="export-ready":
            for unit in units:
                if evaluate(unit) is None:
                    break
            return
        previous = out / (domain + "_coarse_metrics.json")
        scored = read_json(previous)["scored_units"] if previous.is_file() else 0
        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for unit,result in zip(units, executor.map(evaluate, units)):
                results.append(result)
                if len(results) >= scored:
                    summarize(out, domain, units, results)
                    print(domain, len(results), len(units), unit["scene"], unit.get("bag", ""),
                          result["outcome"], result["points3D"], flush=True)

if __name__ == "__main__":
    main()
